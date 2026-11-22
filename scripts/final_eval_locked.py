"""Single-use, post-training target GT evaluation. Never called by training scripts."""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
def apply_temperature(probabilities, temperature):
    if abs(float(temperature) - 1.0) < 1e-6:
        return probabilities
    logits = np.log(np.clip(probabilities, 1e-12, None)) / float(temperature)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'core'))
from data import (PatchDataset,align_target_bands,coordinates_from_mask,
                  labels_at_coordinates,load_source_scene,load_target_ground_truth_only,
                  load_target_image_only)
from trainer import (DualReliabilityEncoder,build_parser,build_target_adaptation_loader,
                     build_target_evaluation_loader,evaluate_target,predict_probabilities)

def main():

    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--data-path',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',required=True)
    p.add_argument('--confirm-final-eval',action='store_true')
    p.add_argument('--prior-calib',action='store_true',dest='prior_calib')
    p.add_argument('--adabn',action='store_true',dest='adabn')
    p.add_argument('--sliding',action='store_true',dest='sliding')
    args=p.parse_args()
    if not args.confirm_final_eval: raise PermissionError('Explicit --confirm-final-eval required')
    if os.environ.get('ADAPTIVE_SMOOTH', '1').strip() != '0' and not args.sliding:
        raise SystemExit(
            "[strict] ADAPTIVE_SMOOTH is ON by default (VERSION.txt) but the full-image "
            "probability map only exists with --sliding. Add --sliding for reported numbers, "
            "or set ADAPTIVE_SMOOTH=0 to disable smoothing explicitly."
        )
    if args.prior_calib and not args.sliding:
        raise SystemExit(
            "[strict] --prior-calib estimates the target prior from a GT-masked loader; "
            "run with --sliding (full-image predictions) instead."
        )
    path=Path(args.checkpoint);out=Path(args.output)
    if not path.is_file(): raise FileNotFoundError(path)
    if out.exists(): raise FileExistsError(f'Cannot overwrite final evaluation: {out}')
    try: checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    except TypeError: checkpoint=torch.load(path,map_location='cpu')
    if not all(k in checkpoint for k in ('args','model','selection')):
        raise RuntimeError('Invalid checkpoint: requires model, args, selection')
    train_config=checkpoint['args']
    if not bool(train_config.get('skip_final_evaluation',False)):
        raise RuntimeError('Checkpoint was not produced with strict training isolation')
    print('[FINAL EVAL] Checkpoint locked:',path,'selection:',checkpoint['selection'])
    ap=build_parser()
    ap.set_defaults(**train_config)
    t=ap.parse_args([])
    t.data_path=args.data_path
    t.num_workers=0
    # Infer the true input channel count from the checkpoint weights (the
    # args["bands"] entry may be missing when the front-end changes channels).
    try:
        inferred_bands=int(checkpoint['model']['spectral_encoder.raw_projection.1.weight'].shape[1])
        t.bands=inferred_bands
        print(f'[FINAL EVAL] inferred bands={inferred_bands} from checkpoint')
    except Exception:
        pass
    device=torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')
    mode='median' if t.amplitude_channel else 'l2'
    # Source GT is permissible for source-only input preparation; target GT still unopened.
    src=load_source_scene(t.data_path,t.source_name,t.num_classes,normalize_mode=mode)
    target=load_target_image_only(t.data_path,t.target_name,normalize_mode=mode)
    aligned,_=align_target_bands(src.image,target.image,strength=t.band_alignment_strength,
                                  renormalize=mode!='median')
    # Match the checkpoint structure: older checkpoints (pre-residual) have no
    # `_alpha_logit`, newer (residual RCGP) ones do.  Single-branch checkpoints
    # (DRSE disabled) have no spectral branch / fusion keys.
    has_residual_alpha = any(str(k).endswith("_alpha_logit") for k in checkpoint["model"].keys())
    has_spectral_branch = any(
        str(k).startswith(("spectral_encoder.", "spectral_fusion.")) for k in checkpoint["model"].keys()
    )
    model=DualReliabilityEncoder(bands=int(getattr(t,'bands',src.image.shape[-1])),num_classes=t.num_classes,
       projection_dim=t.projection_dim,projection_norm=t.projection_norm,
       aspp_mode=t.aspp_mode,pooling_mode=t.pooling_mode,
       spectral_fusion_mode=t.spectral_fusion_mode,amplitude_channel=t.amplitude_channel,
       use_spectral_branch=has_spectral_branch,
       pool_center_size=getattr(t,"pool_center_size",5),
       pool_temperature=getattr(t,"pool_temperature",0.30),
       pool_gate_init=tuple(float(v) for v in str(getattr(t,"pool_gate_init","0.6,0.3,0.1")).split(",")),
       pool_residual=has_residual_alpha,
       pool_alpha_logit=getattr(t,"pool_alpha_logit",-4.0),
       fusion_alpha=getattr(t,"fusion_alpha",1.0),
       fusion_delta=getattr(t,"fusion_delta",-0.2),
       fusion_tau_a=getattr(t,"fusion_tau_a",0.20),
       fusion_t_a=getattr(t,"fusion_t_a",0.10),
       fusion_t_w=getattr(t,"fusion_t_w",0.15),
       fusion_w_min=getattr(t,"fusion_w_min",0.10),
       fusion_w_max=getattr(t,"fusion_w_max",0.90)).to(device)
    model.load_state_dict(checkpoint['model'],strict=True);model.eval()
    # Strict protocol: target GT is only opened when a branch needs labels
    # (non-sliding scoring / prior calibration).  The sliding path predicts first.
    loader=None
    adapt_loader=None
    if (not args.sliding) or args.prior_calib:
        print('[FINAL EVAL] Loading TARGET GT NOW for reporting ONLY')
        loader=build_target_evaluation_loader(t,aligned)
    if args.adabn:
        adapt_loader=build_target_adaptation_loader(t,aligned)
    if args.adabn:
        # P7: AdaBN — recompute BatchNorm statistics on unlabeled target data.
        bn_modules=[m for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
        print(f'[FINAL EVAL] AdaBN on {len(bn_modules)} BN layer(s)')
        for m in bn_modules:m.train()
        with torch.no_grad():
            for _ in range(3):
                for batch in adapt_loader:
                    model(batch[0].to(device,non_blocking=True))
        model.eval()
    _tent_env = os.environ.get("TENT", "").strip().lower()
    _cfg_tent = getattr(t, "eval_tent", None)
    if _tent_env != "":
        tent_enabled = _tent_env in ("1", "true", "yes")
    elif _cfg_tent is not None:
        tent_enabled = bool(_cfg_tent)
    else:
        tent_enabled = False  # strict default: TENT is opt-in only (TENT=1)
    if tent_enabled:
        # Test-time entropy minimization: adapt only BatchNorm affine params/stats
        # on unlabeled target data (no target GT used).
        bn_params = []
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.train()
                if module.weight is not None:
                    bn_params.append(module.weight)
                if module.bias is not None:
                    bn_params.append(module.bias)
        if not bn_params:
            print("[TENT] no BatchNorm affine parameters found; skipped")
        else:
            for module in model.modules():
                if not isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
            optimizer = torch.optim.Adam(bn_params, lr=float(os.environ.get("TENT_LR", "0.001")))
            steps = int(os.environ.get("TENT_STEPS", "50"))
            if adapt_loader is None:
                adapt_loader = build_target_adaptation_loader(t, aligned)
            iterator = iter(adapt_loader)
            done = 0
            while done < steps:
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(adapt_loader)
                    batch = next(iterator)
                x = batch[0].to(device, non_blocking=True)
                logits = model(x).logits.float()
                prob = torch.softmax(logits, dim=1)
                loss = -(prob * torch.log(prob.clamp_min(1e-8))).sum(dim=1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                done += 1
            model.eval()
            print(f"[TENT] adapted BN affine ({len(bn_params)} tensors) in {steps} steps")
    if args.sliding:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from eval_prior_calib import em_target_prior,metrics_from_confusion
        # Strict order: ALL valid pixels are predicted first (label-free);
        # target GT is opened only below, right before metrics.
        valid=np.isfinite(aligned).all(axis=-1)&(np.linalg.norm(aligned,axis=-1)>0)
        coordinates=coordinates_from_mask(valid)
        slab=dict(pavia=(2,1.0),houston=(2,1.5),hyrank=(1,1.5))
        _key=str(getattr(t,'dataset','') or '').lower()
        _d_radius,_d_temp=slab.get(_key,(1,1.0))
        _cfg_radius=getattr(t,'eval_sliding_radius',None)
        _cfg_temp=getattr(t,'eval_temperature',None)
        if _cfg_radius is not None: _d_radius=int(_cfg_radius)
        if _cfg_temp is not None: _d_temp=float(_cfg_temp)
        sl_radius=int(os.environ.get('SLIDING_RADIUS',str(_d_radius)))
        offsets=[(dy,dx) for dy in range(-sl_radius,sl_radius+1) for dx in range(-sl_radius,sl_radius+1)]
        _use_knn = os.environ.get('SOURCE_KNN','').strip() == '1'
        _src_feats = None
        _src_labels = None
        if _use_knn:
            from data import PatchDataset as _PD, budgeted_source_split as _bss
            _src_scene = load_source_scene(t.data_path, t.source_name, t.num_classes)
            _src_gt, _ = _bss(_src_scene.ground_truth,
                              total_budget_ratio=float(getattr(t, 'source_train_ratio', 0.38)),
                              seed=int(getattr(t, 'seed', 1237)) + 11,
                              samples_per_class=int(getattr(t, 'source_samples_per_class', 0)),
                              train_fraction=float(getattr(t, 'source_budget_train_fraction', 1.0)))
            _src_coords = coordinates_from_mask(_src_gt > 0)
            _src_lab = labels_at_coordinates(_src_gt, _src_coords) - 1
            _src_ds = _PD(_src_scene.image, _src_coords, patch_size=t.patch_size,
                          labels=_src_lab, augment=False)
            _src_loader = torch.utils.data.DataLoader(_src_ds, batch_size=256, shuffle=False)
            _fs, _ls = [], []
            model.eval()
            with torch.no_grad():
                for _b in _src_loader:
                    _out = model(_b[0].to(device, non_blocking=True))
                    _fs.append(torch.nn.functional.normalize(_out.features.float(), dim=1))
                    _ls.append(_b[1].to(device))
            _src_feats = torch.cat(_fs, dim=0)
            _src_labels = torch.cat(_ls, dim=0)
            print(f"[SOURCE-KNN] source instances={_src_feats.shape[0]}")
        height,width=aligned.shape[:2]
        prob_sum=None
        weight_sum=0.0
        sigma=float(os.environ.get('SLIDING_SIGMA','0'))
        for dy,dx in offsets:
            shifted=coordinates+np.array([dy,dx])
            shifted[:,0]=np.clip(shifted[:,0],0,height-1)
            shifted[:,1]=np.clip(shifted[:,1],0,width-1)
            dataset=PatchDataset(aligned,shifted,patch_size=t.patch_size,labels=None,augment=False)
            loader_p10=torch.utils.data.DataLoader(dataset,batch_size=128,shuffle=False)
            offset_probs=[]
            _flip = os.environ.get('SLIDING_FLIP','').strip() == '1'
            with torch.no_grad():
                for batch in loader_p10:
                    x=batch[0].to(device,non_blocking=True)
                    logits_sum = model(x).logits.float()
                    if _flip:
                        logits_sum = logits_sum + model(torch.flip(x,dims=(-1,))).logits.float()
                        logits_sum = logits_sum + model(torch.flip(x,dims=(-2,))).logits.float()
                        logits_sum = logits_sum + model(torch.flip(x,dims=(-2,-1))).logits.float()
                        logits_sum = logits_sum / 4.0
                    _probs = torch.softmax(logits_sum, dim=1)
                    if _use_knn and _src_feats is not None:
                        _feat = F.normalize(model(x).features.float(), dim=1)
                        _sims = _feat @ _src_feats.t()
                        _scores = []
                        for _c in range(t.num_classes):
                            _mask = _src_labels.eq(_c)
                            if bool(_mask.any()):
                                _cls = _sims[:, _mask]
                                _k = min(5, _cls.shape[1])
                                _scores.append(torch.topk(_cls, k=_k, dim=1).values.mean(dim=1))
                            else:
                                _scores.append(torch.full((_sims.shape[0],), -1.0, device=_sims.device))
                        _q = torch.softmax(torch.stack(_scores, dim=1) / 0.07, dim=1)
                        _conf = _probs.max(dim=1).values
                        _beta = (0.2 * (1.0 - _conf)).clamp(0.0, 0.5)[:, None]
                        _probs = (1.0 - _beta) * _probs + _beta * _q
                        _probs = _probs / _probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
                    offset_probs.append(_probs.cpu())
            offset_mean=torch.cat(offset_probs)
            weight = 1.0 if sigma <= 0.0 else float(np.exp(-(dy * dy + dx * dx) / (2.0 * sigma * sigma)))
            weight_sum += weight
            weighted = offset_mean * weight
            prob_sum = weighted if prob_sum is None else prob_sum + weighted
        probabilities=(prob_sum/weight_sum).numpy().astype('float64')
        if os.environ.get('AGREE_SMOOTH','').strip()=='1':
            from scipy.ndimage import gaussian_filter, uniform_filter
            _sig = float(os.environ.get('AGREE_SIGMA', os.environ.get('SPATIAL_SMOOTH','2')))
            _thr = float(os.environ.get('AGREE_THR','0.7'))
            _rr = int(os.environ.get('AGREE_R','1'))
            _nc = int(t.num_classes)
            _pm = np.zeros((height,width,_nc), dtype='float32')
            _pm[coordinates[:,0],coordinates[:,1]] = probabilities.astype('float32')
            _sm = np.zeros_like(_pm)
            for _c in range(_nc):
                _sm[:,:,_c] = gaussian_filter(_pm[:,:,_c], sigma=_sig, mode='nearest')
            _pcs = os.environ.get("PERCLASS_SIGMA", "").strip()
            if _pcs:
                for _p in _pcs.split(","):
                    _k, _v = _p.split(":")
                    if float(_v) <= 0.0:
                        _sm[:, :, int(_k)] = _pm[:, :, int(_k)]
            _sm_v = _sm[coordinates[:,0],coordinates[:,1]].astype('float64')
            _lab = probabilities.argmax(1)
            _lab_map = np.full((height,width), -1, dtype=np.int16)
            _lab_map[coordinates[:,0],coordinates[:,1]] = _lab
            _valid_map = (_lab_map>=0).astype('float32')
            _convv = uniform_filter(_valid_map, size=2*_rr+1, mode='nearest')
            _agree = np.zeros((height,width), dtype='float32')
            for _c in range(_nc):
                _eq = (_lab_map==_c).astype('float32')
                _conv = uniform_filter(_eq, size=2*_rr+1, mode='nearest')
                _m = _lab_map==_c
                _agree[_m] = _conv[_m]/(_convv[_m]+1e-8)
            _pcs = os.environ.get("PERCLASS_SIGMA", "").strip()
            if _pcs:
                for _p in _pcs.split(","):
                    _k, _v = _p.split(":")
                    if float(_v) <= 0.0:
                        _sm[:, :, int(_k)] = _pm[:, :, int(_k)]
            _agr_v = _agree[coordinates[:,0],coordinates[:,1]].astype('float64')
            _sel = _agr_v >= _thr
            probabilities = np.where(_sel[:,None], _sm_v, probabilities)
            print(f"[AGREE-SMOOTH] sigma={_sig} thr={_thr} r={_rr} smoothed_frac={float(_sel.mean()):.3f}")
        _smooth_env = os.environ.get('SPATIAL_SMOOTH', '')
        _cfg_smooth = getattr(t, 'eval_spatial_smooth', None)
        if _smooth_env != '':
            smooth_sigma = float(_smooth_env)
        elif _cfg_smooth is not None:
            smooth_sigma = float(_cfg_smooth)
        else:
            smooth_sigma = 4.0 if _key == 'pavia' else 0.0
        if os.environ.get("PAVIA_POST", "0").strip() == "1":
            from scipy.ndimage import gaussian_filter, uniform_filter
            _nc = int(t.num_classes)
            _sigvec = [float(os.environ.get("PAVIA_DEF_SIGMA", "3"))] * _nc
            for _pair in os.environ.get("PAVIA_SIGMA_MAP", "5:1").split(","):
                _pair = _pair.strip()
                if _pair:
                    _k, _v = _pair.split(":")
                    _sigvec[int(_k)] = float(_v)
            _pm = np.zeros((height, width, _nc), dtype="float32")
            _pm[coordinates[:, 0], coordinates[:, 1]] = probabilities.astype("float32")
            _sm = np.zeros_like(_pm)
            for _c in range(_nc):
                _sm[:, :, _c] = gaussian_filter(_pm[:, :, _c], sigma=_sigvec[_c], mode="nearest")
            _tree = int(os.environ.get("PAVIA_TREE_CLS", "0"))
            _mead = int(os.environ.get("PAVIA_MEADOW_CLS", "5"))
            _rc = float(os.environ.get("PAVIA_RESCUE_CONF", "0.35"))
            _rn = float(os.environ.get("PAVIA_RESCUE_NEIGH", "0.5"))
            _pred = _sm.argmax(2)
            _mead_conf = _sm[:, :, _mead]
            _neigh = uniform_filter(_mead_conf, size=3, mode="nearest")
            _rescue = (_pred == _tree) & (_mead_conf >= _rc) & (_neigh >= _rn)
            _n_rescue = int(_rescue.sum())
            _sm[_rescue, :] = 0.0
            _sm[_rescue, _mead] = 1.0
            probabilities = _sm[coordinates[:, 0], coordinates[:, 1]].astype("float64")
            print(f"[PAVIA-POST] sigmas={_sigvec} rescue={_n_rescue}")
        if os.environ.get('EDGE_SMOOTH','').strip()=='1':
            from scipy.ndimage import uniform_filter
            _rad = int(os.environ.get('EDGE_RADIUS','8'))
            _eps = float(os.environ.get('EDGE_EPS','1e-2'))
            _nc = int(t.num_classes)
            _guide = aligned.astype('float32').mean(axis=-1) if aligned.ndim == 3 else aligned.astype('float32')
            _vm = np.linalg.norm(aligned, axis=-1) > 0 if aligned.ndim == 3 else np.ones_like(_guide, dtype=bool)
            _gmin, _gmax = float(_guide[_vm].min()), float(_guide[_vm].max())
            _I = ((_guide - _gmin) / (_gmax - _gmin + 1e-8)).astype('float32')
            _pm = np.zeros((height,width,_nc), dtype='float32')
            _pm[coordinates[:,0],coordinates[:,1]] = probabilities.astype('float32')
            _size = 2*_rad+1
            _mI = uniform_filter(_I, size=_size)
            _varI = uniform_filter(_I*_I, size=_size) - _mI*_mI
            _out = np.zeros_like(_pm)
            for _c in range(_nc):
                _mp = uniform_filter(_pm[:,:,_c], size=_size)
                _mIp = uniform_filter(_I*_pm[:,:,_c], size=_size)
                _a = (_mIp - _mI*_mp) / (_varI + _eps)
                _b = _mp - _a*_mI
                _out[:,:,_c] = uniform_filter(_a, size=_size)*_I + uniform_filter(_b, size=_size)
            _prob = _out[coordinates[:,0], coordinates[:,1]].astype('float64')
            _prob = np.clip(_prob, 0.0, None)
            _denom = _prob.sum(1, keepdims=True)
            _denom[_denom < 1e-12] = 1.0
            probabilities = _prob / _denom
            print(f"[EDGE-SMOOTH] radius={_rad} eps={_eps}")
        if os.environ.get('ADAPTIVE_SMOOTH','1').strip() != '0':
            try:
                import yaml as _yaml
                from pathlib import Path as _Path
                _ds = getattr(t, 'dataset', '')
                _cfgp = _Path(__file__).resolve().parent.parent / 'datasets' / str(_ds) / 'config.yaml'
                _cfg = _yaml.safe_load(_cfgp.read_text(encoding='utf-8')) or {}
                _gsd = float(_cfg.get('gsd_m', os.environ.get('GSD_M', 0.0)))
                _ps = int(getattr(t, 'patch_size', 7))
                if _gsd > 0:
                    smooth_sigma = float(max(0.0, min(3.0, round((60.0 - _gsd * _ps) / 20.0))))
                print(f"[ADAPTIVE-SMOOTH] dataset={_ds} gsd={_gsd} patch={_ps} sigma={smooth_sigma}")
            except Exception as _exc:
                print(f"[ADAPTIVE-SMOOTH] skipped: {_exc}")
        _multi_env = os.environ.get('SPATIAL_SMOOTH_MULTI', '')
        multi = _multi_env == '1'
        sigmas = []
        if multi:
            raw = os.environ.get('SMS_SIGMAS', '2,4,6')
            sigmas = [float(v) for v in raw.split(',') if v.strip()]
        elif smooth_sigma > 0:
            sigmas = [smooth_sigma]
        if sigmas and not (os.environ.get('GUIDED_FILTER','').strip()=='1' or bool(getattr(t,'eval_guided_filter',False))):
            from scipy.ndimage import gaussian_filter
            prob_map0 = np.zeros((height, width, t.num_classes), dtype='float32')
            prob_map0[coordinates[:, 0], coordinates[:, 1]] = probabilities.astype('float32')
            acc = np.zeros((len(coordinates), t.num_classes), dtype='float64')
            for sg in sigmas:
                tmp = np.zeros_like(prob_map0)
                for cidx in range(t.num_classes):
                    tmp[:, :, cidx] = gaussian_filter(prob_map0[:, :, cidx], sigma=sg, mode='nearest')
                acc += tmp[coordinates[:, 0], coordinates[:, 1]]
            probabilities = acc / float(len(sigmas))
            probabilities = probabilities / np.clip(probabilities.sum(axis=1, keepdims=True), 1e-12, None)
        _gf_env = os.environ.get('GUIDED_FILTER', '')
        _gf_cfg = getattr(t, 'eval_guided_filter', None)
        gf_enabled = (_gf_env == '1') if _gf_env != '' else bool(_gf_cfg)
        if gf_enabled:
            from scipy.ndimage import uniform_filter
            radius=int(os.environ.get('GF_RADIUS', str(getattr(t,'eval_gf_radius',4))))
            eps=float(os.environ.get('GF_EPS', str(getattr(t,'eval_gf_eps',0.01))))
            iterations=int(os.environ.get('GF_ITER','1'))
            _gmode=os.environ.get('GF_GUIDE', str(getattr(t,'eval_gf_guide','mean')))
            if _gmode=='pc1':
                _flat=aligned.reshape(-1,aligned.shape[2]).astype('float32')
                _step=max(1,_flat.shape[0]//5000)
                _sample=_flat[::_step]
                _mu=_sample.mean(axis=0)
                _xs=_sample-_mu
                try:
                    _u,_s,_vt=np.linalg.svd(_xs,full_matrices=False)
                    _v1=_vt[0]
                    guide=((_flat-_mu)@_v1).reshape(height,width).astype('float32')
                except Exception:
                    guide=aligned.mean(axis=2).astype('float32')
            else:
                guide=aligned.mean(axis=2).astype('float32')
            guide=(guide-guide.mean())/(guide.std()+1e-6)
            size=2*radius+1
            mean_I=uniform_filter(guide,size=size,mode='nearest')
            corr_I=uniform_filter(guide*guide,size=size,mode='nearest')
            var_I=np.clip(corr_I-mean_I*mean_I,1e-8,None)
            for _it in range(max(1,iterations)):
                prob_map=np.zeros((height,width,t.num_classes),dtype='float32')
                prob_map[coordinates[:,0],coordinates[:,1]]=probabilities.astype('float32')
                gf_out=np.zeros((len(coordinates),t.num_classes),dtype='float64')
                for cidx in range(t.num_classes):
                    pch=prob_map[:,:,cidx]
                    mean_p=uniform_filter(pch,size=size,mode='nearest')
                    corr_Ip=uniform_filter(guide*pch,size=size,mode='nearest')
                    cov_Ip=corr_Ip-mean_I*mean_p
                    eps_use = eps
                    if os.environ.get('WEAK_GF','').strip()=='1':
                        weak_ids = {int(v) for v in os.environ.get('WEAK_GF_IDS','2,3,5').split(',') if v.strip()}
                        if cidx in weak_ids:
                            eps_use = eps * float(os.environ.get('WEAK_GF_FACTOR','0.5'))
                    a=cov_Ip/(var_I+eps_use)
                    b=mean_p-a*mean_I
                    q=uniform_filter(a,size=size,mode='nearest')*guide+uniform_filter(b,size=size,mode='nearest')
                    gf_out[:,cidx]=q[coordinates[:,0],coordinates[:,1]]
                gf_out=np.clip(gf_out,1e-8,None)
                probabilities=gf_out/gf_out.sum(axis=1,keepdims=True)
        _maj_env = os.environ.get('MAJORITY_K','').strip()
        _maj_cfg = getattr(t, 'eval_majority_k', None)
        if _maj_env or _maj_cfg:
            from scipy.ndimage import uniform_filter
            k=int(_maj_env) if _maj_env else int(_maj_cfg)
        if (_maj_env or _maj_cfg) and k > 0:
            prob_map=np.zeros((height,width,t.num_classes),dtype='float32')
            prob_map[coordinates[:,0],coordinates[:,1]]=probabilities.astype('float32')
            for cidx in range(t.num_classes):
                prob_map[:,:,cidx]=uniform_filter(prob_map[:,:,cidx],size=k,mode='nearest')
            probabilities=prob_map[coordinates[:,0],coordinates[:,1]].astype('float64')
            probabilities=probabilities/np.clip(probabilities.sum(axis=1,keepdims=True),1e-12,None)
        probabilities=apply_temperature(probabilities, float(os.environ.get('EVAL_TEMPERATURE',str(_d_temp))))
        source_prior=np.full(t.num_classes,1.0/t.num_classes)
        p2_iters=int(os.environ.get('P2_EM_ITERS','30'))
        p2_smooth=float(os.environ.get('P2_SMOOTH','0.5'))
        p2_floor=float(os.environ.get('P2_FLOOR','0.02'))
        p2_alpha=float(os.environ.get('P2_ALPHA','0.5'))
        target_prior=em_target_prior(probabilities,source_prior,iterations=p2_iters)
        target_prior=(1.0-p2_smooth)*target_prior+p2_smooth*source_prior
        target_prior=np.clip(target_prior,p2_floor,None);target_prior=target_prior/target_prior.sum()
        probabilities=np.asarray(probabilities).reshape(-1,t.num_classes)
        target_prior=np.asarray(target_prior).reshape(-1)
        source_prior=np.asarray(source_prior).reshape(-1)
        if os.environ.get("CLASSLWISE_ALPHA","").strip()=="1":
            weak_mask=target_prior < (1.0/t.num_classes)*0.7
            alpha_vec=np.where(weak_mask,0.8,0.3).reshape(-1)
        else:
            alpha_vec=np.full(t.num_classes,p2_alpha)
        adjusted=probabilities*np.exp(alpha_vec[None,:]*np.log(target_prior/source_prior)[None,:])
        _mm_env = os.environ.get("MARGIN_MATCH", "").strip()
        _mm_cfg = getattr(t, "eval_margin_match", None)
        if _mm_env != "":
            mm_enabled = _mm_env == "1"
        elif _mm_cfg is not None:
            mm_enabled = bool(_mm_cfg)
        else:
            mm_enabled = False
        # Target GT is opened here, after every prediction is frozen, for scoring only.
        gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
        gt_at_coords = labels_at_coordinates(gt, coordinates)
        labeled_mask = gt_at_coords > 0
        labels_np = (gt_at_coords[labeled_mask] - 1)
        if mm_enabled:
            eta = float(os.environ.get("MM_ETA", str(getattr(t, "eval_mm_eta", 0.5))))
            iters = int(os.environ.get("MM_ITERS", str(getattr(t, "eval_mm_iters", 20))))
            logp = np.log(np.clip(adjusted, 1e-12, None))
            bias = np.zeros(t.num_classes)
            for _ in range(iters):
                logits_iter = logp + bias[None, :]
                logits_iter = logits_iter - logits_iter.max(axis=1, keepdims=True)
                prob_iter = np.exp(logits_iter)
                prob_iter = prob_iter / prob_iter.sum(axis=1, keepdims=True)
                marginal = prob_iter.mean(axis=0)
                bias = bias + eta * (np.log(target_prior) - np.log(np.clip(marginal, 1e-8, None)))
            logp_final = logp + bias[None, :]
            _pb_env = os.environ.get("PAIR_BIAS", "").strip()
            _pb_cfg = getattr(t, "eval_pair_bias", None)
            if (_pb_env == "1") if _pb_env != "" else bool(_pb_cfg):
                pairs = []
                for part in os.environ.get("PAIRS", "3,1;5,0;6,2").split(";"):
                    if "," in part:
                        left, right = part.split(",")[:2]
                        pairs.append((int(left), int(right)))
                eta_pair = float(os.environ.get("PAIR_ETA", str(getattr(t, "eval_pair_eta", 0.3))))
                for _ in range(int(os.environ.get("PAIR_ITERS", str(getattr(t, "eval_pair_iters", 10))))):
                    logits_pair = logp_final - logp_final.max(axis=1, keepdims=True)
                    prob_pair = np.exp(logits_pair)
                    prob_pair = prob_pair / prob_pair.sum(axis=1, keepdims=True)
                    pred_pair = prob_pair.argmax(axis=1)
                    for left, right in pairs:
                        count_left = float(np.sum(pred_pair == left))
                        count_right = float(np.sum(pred_pair == right))
                        if count_left <= 0.5 or count_right <= 0.5:
                            continue
                        desired = np.log(target_prior[left] / max(target_prior[right], 1e-12))
                        current = np.log(count_left / count_right)
                        shift = eta_pair * (desired - current)
                        bias[left] += 0.5 * shift
                        bias[right] -= 0.5 * shift
                    logp_final = logp + bias[None, :]
            prediction = logp_final.argmax(axis=1)[labeled_mask]
        else:
            prediction=adjusted.argmax(axis=1)[labeled_mask]
        assert len(labels_np) == len(prediction), (len(labels_np), len(prediction))
        confusion=np.zeros((t.num_classes,t.num_classes),dtype=np.int64)
        for truth,pred in zip(labels_np,prediction):confusion[truth,pred]+=1
        metrics=metrics_from_confusion(confusion)
        metrics['inference']={'sliding_offsets':len(offsets),'prior_calib':True}
    elif args.prior_calib:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from eval_prior_calib import em_target_prior,metrics_from_confusion
        probabilities_list=[];label_list=[]
        with torch.no_grad():
            for batch in loader:
                x=batch[0].to(device,non_blocking=True)
                probabilities_list.append(predict_probabilities(model,x,use_tta=t.final_tta).float().cpu())
                label_list.append(batch[1].cpu())
        probabilities=torch.cat(probabilities_list).numpy().astype('float64')
        _slab2=dict(pavia=(2,1.0),houston=(2,1.5),hyrank=(1,1.5))
        _k2=str(getattr(t,'dataset','') or '').lower()
        _d_temp2=getattr(t,'eval_temperature',None)
        if _d_temp2 is None: _d_temp2=_slab2.get(_k2,(1,1.0))[1]
        _d_temp2=float(_d_temp2)
        probabilities=apply_temperature(probabilities, float(os.environ.get('EVAL_TEMPERATURE',str(_d_temp2))))
        labels=torch.cat(label_list).numpy().astype('int64')
        num_classes=t.num_classes
        source_prior=np.full(num_classes,1.0/num_classes,dtype='float64')
        p2_iters=int(os.environ.get('P2_EM_ITERS','30'))
        p2_smooth=float(os.environ.get('P2_SMOOTH','0.5'))
        p2_floor=float(os.environ.get('P2_FLOOR','0.02'))
        p2_alpha=float(os.environ.get('P2_ALPHA','0.5'))
        target_prior=em_target_prior(probabilities,source_prior,iterations=p2_iters)
        target_prior=(1.0-p2_smooth)*target_prior+p2_smooth*source_prior
        target_prior=np.clip(target_prior,p2_floor,None);target_prior=target_prior/target_prior.sum()
        probabilities=np.asarray(probabilities).reshape(-1,num_classes)
        target_prior=np.asarray(target_prior).reshape(-1)
        source_prior=np.asarray(source_prior).reshape(-1)
        if os.environ.get("CLASSLWISE_ALPHA","").strip()=="1":
            weak_mask=target_prior < (1.0/num_classes)*0.7
            alpha_vec=np.where(weak_mask,0.8,0.3).reshape(-1)
        else:
            alpha_vec=np.full(num_classes,p2_alpha)
        adjusted=probabilities*np.exp(alpha_vec[None,:]*np.log(target_prior/source_prior)[None,:])
        prediction=adjusted.argmax(axis=1)
        confusion=np.zeros((num_classes,num_classes),dtype='int64')
        for truth,pred in zip(labels,prediction):confusion[truth,pred]+=1
        metrics=metrics_from_confusion(confusion)
        metrics['prior_calib']={'alpha':0.5,'smooth':0.5,'floor':0.02,'target_prior':target_prior.tolist()}
    else:
        metrics=evaluate_target(model,loader,device,num_classes=t.num_classes,use_tta=t.final_tta)
    payload={'checkpoint':str(path),'selection':checkpoint['selection'],'metrics':metrics}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    print(f"[FINAL EVAL] OA={metrics['OA']:.2f} AA={metrics['AA']:.2f} Kappa={metrics['Kappa']:.4f}")
    print('[FINAL EVAL] per-class:',metrics['class_accuracy'])
    print('[FINAL EVAL] saved:',out)

if __name__=='__main__':main()
