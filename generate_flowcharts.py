# -*- coding: utf-8 -*-
"""Generate publication-grade, fully editable PPTX flowcharts for RMPDA-Net.

Contains 4 slides in standard 16:9 widescreen:
  Slide 1: Overall Framework & Dual-Reliability Architecture
  Slide 2: Innovation 1 - RGRAT (Reliability-Guided Residual Amplitude Transfer)
  Slide 3: Innovation 2 - DRSE Dual-Branch Encoder & Submodules (SS-MASPP, RCGP, CARF)
  Slide 4: Innovation 3 - RMPM Multi-Prototype Memory & Self-Training Pipeline
"""

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pptx
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml import parse_xml

# Directory setup
ASSET_DIR = Path("pptx_assets")
ASSET_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------- #
# Helper: Pre-generate academic illustration assets for embedding
# --------------------------------------------------------------------------- #
def generate_assets():
    # 1. Source HSI Cube (False-color 3D block representation)
    fig = plt.figure(figsize=(2.2, 2.2), dpi=250)
    ax = fig.add_subplot(111, projection='3d')
    X, Y = np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 15))
    cmaps = ['autumn', 'summer', 'winter', 'viridis']
    for idx, (z, c) in enumerate(zip([0, 0.4, 0.8, 1.2], cmaps)):
        Z = np.sin(X * 2.5) * np.cos(Y * 2.5) * 0.2 + z
        ax.contourf(X, Y, Z, zdir='z', offset=z, cmap=c, alpha=0.85)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    plt.savefig(ASSET_DIR / "source_cube.png", bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

    # 2. Target HSI Cube (Different spectral distribution)
    fig = plt.figure(figsize=(2.2, 2.2), dpi=250)
    ax = fig.add_subplot(111, projection='3d')
    cmaps_t = ['magma', 'plasma', 'cividis', 'Spectral']
    for idx, (z, c) in enumerate(zip([0, 0.4, 0.8, 1.2], cmaps_t)):
        Z = np.cos(X * 3.0) * np.sin(Y * 3.0) * 0.2 + z
        ax.contourf(X, Y, Z, zdir='z', offset=z, cmap=c, alpha=0.85)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    plt.savefig(ASSET_DIR / "target_cube.png", bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

    # 3. Center Pixel Spectrum Curve & Derivatives
    fig, ax = plt.subplots(figsize=(3.4, 1.3), dpi=250)
    wl = np.linspace(400, 1000, 100)
    raw = 0.45 + 0.35 * np.sin(wl / 110) * np.exp(-((wl - 680) / 180)**2) + 0.08 * np.cos(wl / 45)
    d1 = np.gradient(raw) * 8
    d2 = np.gradient(d1) * 8
    ax.plot(wl, raw, color='#1E88E5', lw=2.0, label='Raw xc')
    ax.plot(wl, d1 + 0.45, color='#FB8C00', lw=1.4, linestyle='--', label="1st Diff dxc")
    ax.plot(wl, d2 + 0.2, color='#43A047', lw=1.2, linestyle=':', label="2nd Diff d2xc")
    ax.set_title("Multi-Order Spectral Signature", fontsize=8.5, fontweight='bold', pad=3, color='#1A237E')
    ax.set_axis_off()
    fig.subplots_adjust(0.04, 0.04, 0.96, 0.88)
    plt.savefig(ASSET_DIR / "spectrum_plot.png", bbox_inches='tight', pad_inches=0.02, transparent=False, facecolor='#FFFFFF')
    plt.close()

    # 4. Classification Map (Simulated segmentation pseudo-color patch)
    fig, ax = plt.subplots(figsize=(1.8, 1.8), dpi=250)
    np.random.seed(42)
    cls_map = np.zeros((30, 30))
    for i in range(5):
        cx, cy = np.random.randint(5, 25, 2)
        r = np.random.randint(3, 8)
        y, x = np.ogrid[:30, :30]
        mask = (x - cx)**2 + (y - cy)**2 <= r**2
        cls_map[mask] = (i + 1) * 20
    ax.imshow(cls_map, cmap='tab10')
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    plt.savefig(ASSET_DIR / "pred_map.png", bbox_inches='tight', pad_inches=0)
    plt.close()

    # 5. Multi-subprototype Cluster scatter plot
    fig, ax = plt.subplots(figsize=(2.6, 1.5), dpi=250)
    pts1 = np.random.randn(25, 2) * 0.25 + [-0.6, -0.4]
    pts2 = np.random.randn(25, 2) * 0.25 + [0.5, -0.3]
    pts3 = np.random.randn(25, 2) * 0.25 + [0.0, 0.7]
    ax.scatter(pts1[:, 0], pts1[:, 1], c='#42A5F5', s=16, alpha=0.6, edgecolors='none')
    ax.scatter(pts2[:, 0], pts2[:, 1], c='#66BB6A', s=16, alpha=0.6, edgecolors='none')
    ax.scatter(pts3[:, 0], pts3[:, 1], c='#AB47BC', s=16, alpha=0.6, edgecolors='none')
    ax.scatter([-0.6, 0.5, 0.0], [-0.4, -0.3, 0.7], c=['#0D47A1', '#1B5E20', '#4A148C'],
               s=75, marker='*', edgecolors='gold', lw=1.2)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    plt.savefig(ASSET_DIR / "subproto_clusters.png", bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

# --------------------------------------------------------------------------- #
# Visual Styles & Colors
# --------------------------------------------------------------------------- #
CLR_TITLE_MAIN = RGBColor(18, 30, 49)        # Deep Navy
CLR_SUBTITLE   = RGBColor(85, 105, 130)      # Slate Gray

BLUE_BG   = RGBColor(238, 245, 255); BLUE_BORDER   = RGBColor(66, 133, 244)
GREEN_BG  = RGBColor(238, 252, 244); GREEN_BORDER  = RGBColor(46, 150, 75)
ORANGE_BG = RGBColor(255, 246, 236); ORANGE_BORDER = RGBColor(230, 120, 10)
PURPLE_BG = RGBColor(247, 242, 255); PURPLE_BORDER = RGBColor(145, 60, 220)
CORAL_BG  = RGBColor(255, 240, 240); CORAL_BORDER  = RGBColor(220, 60, 50)
GRAY_BG   = RGBColor(248, 250, 252); GRAY_BORDER   = RGBColor(200, 210, 225)
WHITE     = RGBColor(255, 255, 255); DARK_TEXT     = RGBColor(30, 35, 45)

def create_deck():
    prs = pptx.Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs

def add_header(slide, title_text, category_badge, subtitle_text):
    # Category badge
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.32), Inches(1.85), Inches(0.34))
    badge.fill.solid(); badge.fill.fore_color.rgb = RGBColor(26, 115, 232)
    badge.line.color.rgb = RGBColor(26, 115, 232)
    tf_b = badge.text_frame; tf_b.word_wrap = False
    tf_b.margin_top = Inches(0.04); tf_b.margin_bottom = Inches(0.04)
    p_b = tf_b.paragraphs[0]; p_b.text = category_badge
    p_b.font.size = Pt(10); p_b.font.bold = True; p_b.font.color.rgb = WHITE
    p_b.alignment = PP_ALIGN.CENTER

    # Main Title
    tb_title = slide.shapes.add_textbox(Inches(2.55), Inches(0.28), Inches(10.2), Inches(0.42))
    tf_t = tb_title.text_frame; tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]; p_t.text = title_text
    p_t.font.size = Pt(17.5); p_t.font.bold = True; p_t.font.color.rgb = CLR_TITLE_MAIN

    # Subtitle
    tb_sub = slide.shapes.add_textbox(Inches(2.55), Inches(0.68), Inches(10.2), Inches(0.32))
    tf_s = tb_sub.text_frame; tf_s.word_wrap = True
    p_s = tf_s.paragraphs[0]; p_s.text = subtitle_text
    p_s.font.size = Pt(10.5); p_s.font.color.rgb = CLR_SUBTITLE

def draw_card(slide, left, top, width, height, title="", bg_color=GRAY_BG, border_color=GRAY_BORDER, is_dashed=False):
    # Main container shape
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid(); shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.5 if is_dashed else 1.2)
    shape.line.dash_style = pptx.enum.dml.MSO_LINE.DASH if is_dashed else pptx.enum.dml.MSO_LINE.SOLID
    
    # If title provided, render a clean docked tab/badge at the top-left of the card
    if title:
        tw = min(width - 0.3, max(1.6, len(title) * 0.11 + 0.3))
        badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left + 0.15), Inches(top + 0.08), Inches(tw), Inches(0.26))
        badge.fill.solid(); badge.fill.fore_color.rgb = WHITE
        badge.line.color.rgb = border_color
        badge.line.width = Pt(1.0)
        tf = badge.text_frame; tf.word_wrap = False
        tf.margin_left = Inches(0.08); tf.margin_right = Inches(0.08)
        tf.margin_top = Inches(0.01); tf.margin_bottom = Inches(0.01)
        p = tf.paragraphs[0]; p.text = title
        p.font.size = Pt(9.5); p.font.bold = True; p.font.color.rgb = border_color
        p.alignment = PP_ALIGN.CENTER
    return shape

def draw_module(slide, left, top, width, height, title, subtext="", bg_color=WHITE, border_color=BLUE_BORDER, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE, text_color=DARK_TEXT, title_size=10.0, sub_size=8.5):
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid(); shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.2)
    
    tf = shape.text_frame; tf.word_wrap = True
    tf.margin_left = Inches(0.06); tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.05); tf.margin_bottom = Inches(0.05)
    
    p = tf.paragraphs[0]; p.text = title
    p.font.size = Pt(title_size); p.font.bold = True; p.font.color.rgb = text_color
    p.alignment = PP_ALIGN.CENTER
    
    if subtext:
        for line in subtext.split("\n"):
            p2 = tf.add_paragraph()
            p2.text = line
            p2.font.size = Pt(sub_size)
            p2.font.color.rgb = RGBColor(90, 105, 120)
            p2.alignment = PP_ALIGN.CENTER
    return shape

def draw_arrow(slide, x1, y1, x2, y2, color=RGBColor(80, 100, 120), line_width=1.5, label=""):
    connector = slide.shapes.add_connector(
        pptx.enum.shapes.MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    connector.line.color.rgb = color
    connector.line.width = Pt(line_width)
    try:
        connector.line._ln.append(
            parse_xml('<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>')
        )
    except Exception:
        pass
    
    if label:
        cx = (x1 + x2) / 2.0 - 0.6
        cy = (y1 + y2) / 2.0 - 0.16
        tb = slide.shapes.add_textbox(Inches(cx), Inches(cy), Inches(1.2), Inches(0.3))
        tf = tb.text_frame; tf.word_wrap = False
        tf.margin_top = Inches(0.02); tf.margin_bottom = Inches(0.02)
        p = tf.paragraphs[0]; p.text = label
        p.font.size = Pt(8.5); p.font.bold = True; p.font.color.rgb = color
        p.alignment = PP_ALIGN.CENTER
    return connector


# --------------------------------------------------------------------------- #
# SLIDE 1: OVERALL FRAMEWORK (总流程图)
# --------------------------------------------------------------------------- #
def build_slide_1(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "RMPDA-Net: Overall Architecture & Dual-Reliability Framework",
               "CORE FRAMEWORK",
               "End-to-end UDA pipeline: Amplitude Transfer (RGRAT) → Dual-Branch Encoder (DRSE) → Memory & Alignment (RMPM)")

    # 1. Input Hyperspectral Data Section (Left Column)
    draw_card(slide, 0.5, 1.15, 2.5, 3.8, "Input Hyperspectral Data", GRAY_BG, GRAY_BORDER)
    slide.shapes.add_picture(str(ASSET_DIR / "source_cube.png"), Inches(0.62), Inches(1.5), width=Inches(0.95))
    draw_module(slide, 1.65, 1.5, 1.25, 0.42, "Source HSI", "Labeled Xs ∈ ℝ^(B×H×W)", BLUE_BG, BLUE_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 1.65, 2.02, 1.25, 0.38, "Source Patch", "Patch xs", WHITE, BLUE_BORDER, title_size=8.5, sub_size=7)

    slide.shapes.add_picture(str(ASSET_DIR / "target_cube.png"), Inches(0.62), Inches(2.65), width=Inches(0.95))
    draw_module(slide, 1.65, 2.65, 1.25, 0.42, "Target HSI", "Unlabeled Xt ∈ ℝ^(B×H×W)", ORANGE_BG, ORANGE_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 1.65, 3.17, 1.25, 0.38, "Target Patch", "Patch xt", WHITE, ORANGE_BORDER, title_size=8.5, sub_size=7)

    # RGRAT Module Block
    draw_module(slide, 0.62, 3.82, 2.26, 0.95, "Innovation 1: RGRAT Module",
                "Reliability-Guided Residual Amplitude Transfer\nxs_rgrat = iFFT2(A_mod, φ_s)\nCalibrates cross-domain spectral style",
                ORANGE_BG, ORANGE_BORDER, title_size=9.5, sub_size=7.5)

    # 2. Main Encoder: DRSE (Center Section)
    draw_card(slide, 3.15, 1.15, 6.8, 3.8, "Innovation 2: DRSE (Dual-Branch Reliability Spectral-Spatial Encoder)", BLUE_BG, BLUE_BORDER, is_dashed=True)
    
    # Shared Stem Front-end
    draw_module(slide, 3.3, 1.52, 0.95, 3.25, "Shared\nStem\nFront\nConv3D",
                "Kernel 7x3x3\nB → 16 bands\nPreserves local\n3D continuity", WHITE, BLUE_BORDER, title_size=9.5, sub_size=7.5)

    # Top Branch: Spatial-Context Branch
    draw_card(slide, 4.4, 1.5, 4.35, 1.55, "Spatial-Context Branch (Semantic Context)", GREEN_BG, GREEN_BORDER)
    draw_module(slide, 4.5, 1.88, 0.95, 1.05, "3D-Conv\nStages", "Conv3D 3x3x3\nResidual\nDepth Squeeze", WHITE, GREEN_BORDER, title_size=8.5, sub_size=7.2)
    draw_arrow(slide, 5.45, 2.4, 5.65, 2.4, GREEN_BORDER)
    draw_module(slide, 5.65, 1.88, 0.95, 1.05, "2D ResNet\nBackbone", "3 ResBlocks\nChannels:\n64 → 96 → 128", WHITE, GREEN_BORDER, title_size=8.5, sub_size=7.2)
    draw_arrow(slide, 6.6, 2.4, 6.8, 2.4, GREEN_BORDER)
    draw_module(slide, 6.8, 1.88, 0.95, 1.05, "SS-MASPP\nScale Select", "Atrous d=1,2,3\nChannel\nAttention", WHITE, GREEN_BORDER, title_size=8.5, sub_size=7.2)
    draw_arrow(slide, 7.75, 2.4, 7.95, 2.4, GREEN_BORDER)
    draw_module(slide, 7.95, 1.88, 0.7, 1.05, "RCGP\nPooling", "Center Focus\nResidual GAP\nα·(v_g - v_gap)", WHITE, GREEN_BORDER, title_size=8.0, sub_size=7.0)

    # Bottom Branch: Center Spectral-Shape Branch
    draw_card(slide, 4.4, 3.22, 4.35, 1.55, "Center Spectral-Shape Branch (CSSE)", ORANGE_BG, ORANGE_BORDER)
    draw_module(slide, 4.5, 3.6, 1.0, 1.05, "Center Pixel\nSpectrum", "1D Vector xc\nRaw ⊕ dxc ⊕ d2xc\nDifferential", WHITE, ORANGE_BORDER, title_size=8.5, sub_size=7.2)
    draw_arrow(slide, 5.5, 4.12, 5.7, 4.12, ORANGE_BORDER)
    draw_module(slide, 5.7, 3.6, 1.25, 1.05, "1D Shape\nEncoder", "1D Conv + MLP\nLog-Amplitude\nShape Head", WHITE, ORANGE_BORDER, title_size=8.5, sub_size=7.2)
    draw_arrow(slide, 6.95, 4.12, 7.15, 4.12, ORANGE_BORDER)
    draw_module(slide, 7.15, 3.6, 0.85, 1.05, "Spectral\nFeature zs", "Aux Logits y_s\nAux CE Loss", WHITE, ORANGE_BORDER, title_size=8.5, sub_size=7.2)

    # Right of DRSE: CARF Fusion
    draw_module(slide, 8.9, 1.88, 0.95, 2.8, "CARF\nSpectral\nReliability\nFusion",
                "Cosine Sim\nAgreement\nAdaptive Gate\nw ∈ [0.1, 0.9]\nz = w·zc + (1-w)zs",
                PURPLE_BG, PURPLE_BORDER, title_size=9.5, sub_size=7.5)
    draw_arrow(slide, 8.65, 2.4, 8.9, 2.7, PURPLE_BORDER, label="zc")
    draw_arrow(slide, 8.0, 4.12, 8.9, 3.9, PURPLE_BORDER, label="zs")

    # 3. Classifier & Outputs (Right Column)
    draw_card(slide, 10.15, 1.15, 2.65, 3.8, "Classification & Inference", PURPLE_BG, PURPLE_BORDER)
    draw_arrow(slide, 9.85, 3.28, 10.35, 3.28, PURPLE_BORDER, label="Fused z")
    draw_module(slide, 10.35, 1.6, 1.3, 0.85, "Cosine Classifier", "Scale τ = 16.0\nNormalized Prototypes", WHITE, PURPLE_BORDER, title_size=9.5, sub_size=8)
    draw_arrow(slide, 11.0, 2.45, 11.0, 2.8, PURPLE_BORDER)
    draw_module(slide, 10.35, 2.8, 1.3, 0.85, "Prediction Map", "Class Probabilities P\nLocked Sliding Eval", WHITE, PURPLE_BORDER, title_size=9.5, sub_size=8)
    slide.shapes.add_picture(str(ASSET_DIR / "pred_map.png"), Inches(11.8), Inches(2.2), width=Inches(0.85))

    # 4. Bottom Row Left: Training Objectives (Four Loss Families)
    draw_card(slide, 0.5, 5.15, 5.75, 2.05, "Comprehensive Training Objectives (Four Loss Families)", CORAL_BG, CORAL_BORDER)
    draw_module(slide, 0.62, 5.52, 1.3, 1.5, "1. Supervision L_sup",
                "• Source CE (L_ce)\n• RGRAT Styled CE\n• Spectral Aux CE\nDirect class supervision", WHITE, CORAL_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 2.02, 5.52, 1.35, 1.5, "2. Alignment L_align",
                "• CCC (Contrastive)\n• Source Metric Loss\n• CORAL Covariance\n• RW-CMM Mean Match", WHITE, CORAL_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 3.47, 5.52, 1.35, 1.5, "3. Consistency L_cons",
                "• Style Pair Invariance\n• Scale-MI Consistency\n• Teacher Soft Distill\nPerturbation robustness", WHITE, CORAL_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 4.92, 5.52, 1.22, 1.5, "4. Self-Train L_self",
                "• Reliability-Weighted\n  Pseudo-Label CE\n• Target Prior Gate\n• Adaptive Margin", WHITE, CORAL_BORDER, title_size=9, sub_size=7.5)

    # 5. Bottom Row Right: RMPM Innovation 3
    draw_card(slide, 6.45, 5.15, 6.35, 2.05, "Innovation 3: RMPM (Reliability-Guided Multi-Prototype Memory)", BLUE_BG, BLUE_BORDER)
    draw_module(slide, 6.6, 5.52, 1.85, 1.5, "Multi-Reliability Scoring",
                "• Teacher Conf c = max(p)\n• Margin m = p(1) - p(2)\n• Cross-View Agreement\n• 8-Neighbor Spatial Veto\nR = (c · agr_v · agr_s)^(1/3)",
                WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 8.55, 5.52, 2.05, 1.5, "Multi-Tier Sample Filtering",
                "• Cleanlab Noise Pruning\n• Class-Balanced Top-K\n• Starvation Class Rescue\n• Collapse Guard Gate\n• Running Prior π_t",
                WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 10.7, 5.52, 1.95, 1.5, "Multi-Subprototype Bank",
                "• Source Anchors Ps^c\n• Target Sub-prototypes Pt,k^c\n• Reliability Dynamic Update\n• Source-Target Blending\nAc = (1-μ)Ps + μPt",
                WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)

    # Feedback Arrows
    draw_arrow(slide, 10.35, 4.15, 9.8, 5.15, BLUE_BORDER, line_width=1.5, label="Target Preds")
    draw_arrow(slide, 7.8, 5.15, 7.8, 4.5, CORAL_BORDER, line_width=1.5, label="Loss Feedback")


# --------------------------------------------------------------------------- #
# SLIDE 2: INNOVATION 1 - RGRAT 细节流程图
# --------------------------------------------------------------------------- #
def build_slide_2(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Innovation 1: RGRAT (Reliability-Guided Residual Amplitude Transfer)",
               "MODULE 1 DETAILS",
               "Cross-Domain Spectral Amplitude Calibration via Phase-Energy Coherence & Safety Gating (core/rgrat.py)")

    # Step 1: 2D Spatial FFT Decomposition
    draw_card(slide, 0.5, 1.25, 3.8, 5.85, "Step 1: 2D Spatial FFT Decomposition", BLUE_BG, BLUE_BORDER)
    slide.shapes.add_picture(str(ASSET_DIR / "source_cube.png"), Inches(0.7), Inches(1.7), width=Inches(1.2))
    slide.shapes.add_picture(str(ASSET_DIR / "target_cube.png"), Inches(2.3), Inches(1.7), width=Inches(1.2))
    draw_module(slide, 0.7, 2.95, 1.6, 0.65, "Source Patch xs", "xs ∈ ℝ^(B×C×H×W)\nSpatial Domain", WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 2.3, 2.95, 1.6, 0.65, "Target Patch xt", "xt ∈ ℝ^(B×C×H×W)\nSpatial Domain", WHITE, ORANGE_BORDER, title_size=9, sub_size=7.5)
    
    draw_arrow(slide, 1.5, 3.65, 1.5, 4.05, BLUE_BORDER)
    draw_arrow(slide, 3.1, 3.65, 3.1, 4.05, ORANGE_BORDER)
    
    draw_module(slide, 0.7, 4.05, 1.6, 1.15, "2D FFT Analysis", "F(xs) = As · exp(j·φ_s)\nAs: Amplitude (Style)\nφ_s: Phase (Geometry)\nDecouples style & content", WHITE, BLUE_BORDER, title_size=9, sub_size=7.2)
    draw_module(slide, 2.3, 4.05, 1.6, 1.15, "2D FFT Analysis", "F(xt) = At · exp(j·φ_t)\nAt: Amplitude\nφ_t: Phase\nTarget style reference", WHITE, ORANGE_BORDER, title_size=9, sub_size=7.2)

    draw_module(slide, 0.7, 5.4, 3.2, 1.5, "Target Reference EMA Update",
                "L̄_t ← (1 - μ_ema)·L̄_t + μ_ema·log(At)\n"
                "• Maintained across training epochs (μ = 0.90)\n"
                "• Smooths batch-level sensor noise and cloud variations\n"
                "• Provides stable domain-level target spectral style reference",
                BLUE_BG, BLUE_BORDER, title_size=9.5, sub_size=8)

    # Step 2: Tri-Factor Reliability Estimation
    draw_card(slide, 4.55, 1.25, 4.55, 5.85, "Step 2: Tri-Factor Reliability Estimation", GREEN_BG, GREEN_BORDER)
    draw_module(slide, 4.75, 1.7, 4.15, 0.75, "Amplitude Residual Calculation",
                "Δ = clip(L̄_t - log(As), -δ_clip, +δ_clip)\nQuantifies domain-level spectral style discrepancy (clip=3.0)",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    # 3 Factors
    draw_module(slide, 4.75, 2.58, 4.15, 0.95, "Factor 1: Circular Phase Coherence (R_phase)",
                "Coh(φ) = | 1/(C-1) Σ_{c=1}^{C-1} exp(j(φ_{c+1} - φ_c)) |\n"
                "Measures physical cross-band phase consistency to avoid structural distortion.",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)
    
    draw_module(slide, 4.75, 3.65, 4.15, 0.95, "Factor 2: Spectral Energy Reliability (R_energy)",
                "R_energy = σ( (log(As) - μ_energy) / (τ_e · σ_energy) )\n"
                "Normalizes energy distribution; downweights weak noise & dark current anomalies.",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 4.75, 4.72, 4.15, 0.95, "Factor 3: Transfer Safety Factor (S_amp)",
                "S_amp = exp( -|Δ| / τ_amp )\n"
                "Exponential decay penalty that automatically reins in excessive amplitude swings.",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 4.75, 5.8, 4.15, 1.1, "Unified Frequency Reliability (R)",
                "R = R_phase · (0.20 + 0.80 R_energy) · S_amp ∈ [0, 1]\n"
                "Multi-perspective confidence gating that selectively allows amplitude transfer\n"
                "only at physically reliable spatial-spectral frequencies.",
                GREEN_BG, GREEN_BORDER, title_size=10, sub_size=8)

    # Step 3: Reconstruction & Downstream Losses
    draw_card(slide, 9.35, 1.25, 3.45, 5.85, "Step 3: Gated Transfer & Invariance Loss", ORANGE_BG, ORANGE_BORDER)
    
    draw_module(slide, 9.55, 1.7, 3.05, 1.1, "Adaptive Transfer Gate (G)",
                "G = clip(λ_str · M_low · R, 0, 1)\n"
                "• M_low: Low-frequency spatial mask\n"
                "• Limits transfer to structural/smooth regions\n"
                "• Preserves sharp high-frequency edges",
                WHITE, ORANGE_BORDER, title_size=9.5, sub_size=7.5)
    
    draw_arrow(slide, 11.07, 2.85, 11.07, 3.15, ORANGE_BORDER)

    draw_module(slide, 9.55, 3.15, 3.05, 1.25, "Spectrum Reconstruction",
                "A' = exp( log(As) + G · Δ )\n"
                "xs_rgrat = Re( iFFT2( A' · exp(j·φ_s) ) )\n"
                "Synthesizes target-styled source patch with:\n"
                "✓ Target-like spectral amplitude\n"
                "✓ Original source spatial semantic layout",
                WHITE, ORANGE_BORDER, title_size=9.5, sub_size=7.5)

    draw_arrow(slide, 11.07, 4.45, 11.07, 4.75, ORANGE_BORDER)

    draw_module(slide, 9.55, 4.75, 3.05, 2.15, "RGRAT Loss Formulations",
                "• Styled Supervision Loss:\n"
                "  L_style_sup = CE( Net(xs_rgrat), ys )\n"
                "  Enforces correct classification under target style.\n\n"
                "• Style Pair Consistency Loss:\n"
                "  L_pair = || z(xs) - z(xs_rgrat) ||_2^2\n"
                "  Enforces representation invariance between original\n"
                "  and amplitude-transferred views.",
                WHITE, CORAL_BORDER, title_size=9.5, sub_size=7.5)


# --------------------------------------------------------------------------- #
# SLIDE 3: INNOVATION 2 - DRSE 双分支与核心子模块
# --------------------------------------------------------------------------- #
def build_slide_3(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Innovation 2: DRSE (Dual-Branch Reliability Spectral-Spatial Encoder)",
               "MODULE 2 DETAILS",
               "Architectural Details of SS-MASPP (Scale-Selective ASPP), RCGP (Residual Center Pooling), & CARF")

    # 1. SS-MASPP Submodule
    draw_card(slide, 0.5, 1.25, 3.9, 5.85, "Submodule (A): SS-MASPP (Scale-Selective ASPP)", GREEN_BG, GREEN_BORDER)
    draw_module(slide, 0.7, 1.7, 3.5, 0.65, "Input Feature Map Fin ∈ ℝ^(C×H×W)", "Output of 2D Semantic CNN (128-d, HxW = 7x7 / 5x5)", WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)
    
    # 4 Parallel Branches
    draw_module(slide, 0.7, 2.45, 3.5, 0.65, "Branch 0: Conv 1x1 (Local Pixel Detail)", "Receptive field 1x1, Channels = 32", WHITE, GREEN_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 0.7, 3.18, 3.5, 0.65, "Branch 1: Atrous Conv 3x3, Rate d = 1", "Small field (3x3), Channels = 32", WHITE, GREEN_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 0.7, 3.91, 3.5, 0.65, "Branch 2: Atrous Conv 3x3, Rate d = 2", "Medium field (5x5), Channels = 32", WHITE, GREEN_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 0.7, 4.64, 3.5, 0.65, "Branch 3: Atrous Conv 3x3, Rate d = 3", "Large contextual field (7x7), Channels = 32", WHITE, GREEN_BORDER, title_size=9, sub_size=7.5)

    draw_module(slide, 0.7, 5.4, 3.5, 1.5, "Softmax Multi-Scale Attention Selector",
                "1. Global GAP on each branch → s_i ∈ ℝ^C\n"
                "2. Channel Attention Weights: α = Softmax(MLP([s0, s1, s2, s3]))\n"
                "3. Scale-Fused Output: F_aspp = Σ_{i=0}^3 α_i · F_i\n"
                "Dynamically adapts multi-scale receptive field for complex land cover.",
                GREEN_BG, GREEN_BORDER, title_size=9, sub_size=7.5)

    # 2. RCGP Submodule
    draw_card(slide, 4.7, 1.25, 3.9, 5.85, "Submodule (B): RCGP (Residual Center Pooling)", BLUE_BG, BLUE_BORDER)
    draw_module(slide, 4.9, 1.7, 3.5, 0.65, "Input Scale Feature F_aspp ∈ ℝ^(C×H×W)", "Scale-aggregated spatial feature", WHITE, BLUE_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 4.9, 2.45, 3.5, 0.7, "Path 1: Global Average Pooling (v_gap)", "Full-patch context: v_gap = 1/(HW) Σ_{h,w} F_{h,w}", WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 4.9, 3.23, 3.5, 0.7, "Path 2: Center Region Crop (v_center)", "Center kxk window pooling (e.g. 3x3 or 5x5 center)", WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)
    draw_module(slide, 4.9, 4.01, 3.5, 0.7, "Path 3: Attention-Guided Context (v_att)", "Spatial attention map: A = Softmax(W_a · F / τ)", WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)

    draw_module(slide, 4.9, 4.8, 3.5, 0.95, "3-Way Learnable Softmax Gating",
                "[g_gap, g_center, g_att] = Softmax(w_gate)\n"
                "v_guided = g_gap·v_gap + g_center·v_center + g_att·v_att\n"
                "Balances overall context with center ground-truth semantics.",
                WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)

    draw_module(slide, 4.9, 5.85, 3.5, 1.05, "Residual Calibration Shortcut",
                "v_final = v_gap + α · (v_guided - v_gap)\n"
                "α = Sigmoid(α_logit) (initialized ≈ 0.018)\n"
                "Guarantees baseline stability while learning center focus.",
                BLUE_BG, BLUE_BORDER, title_size=9, sub_size=7.5)

    # 3. Center Spectral Branch & CARF Submodule
    draw_card(slide, 8.9, 1.25, 3.9, 5.85, "Submodule (C): CSSE Branch & CARF Fusion", PURPLE_BG, PURPLE_BORDER)
    slide.shapes.add_picture(str(ASSET_DIR / "spectrum_plot.png"), Inches(9.1), Inches(1.7), width=Inches(3.5))
    
    draw_module(slide, 9.1, 3.12, 3.5, 0.95, "Center Spectral-Shape Encoder (CSSE)",
                "• Inputs: Raw spectrum xc ⊕ 1st Diff dxc ⊕ 2nd Diff d2xc\n"
                "• 1D CNN + MLP shape embedding\n"
                "• Yields spectral feature zs ∈ ℝ^D and aux logits y_aux",
                WHITE, ORANGE_BORDER, title_size=9, sub_size=7.5)

    draw_module(slide, 9.1, 4.18, 3.5, 1.45, "CARF: Confidence-Agreement Representation Fusion",
                "1. Cosine Representation Similarity:\n"
                "   S_rep = cos(zc, zs) = (zc^T zs) / (||zc|| ||zs||)\n"
                "2. Semantic Agreement / Margin Veto:\n"
                "   Checks prediction consistency between branches\n"
                "3. Dynamic Gate: w = clamp(σ(W_f [zc, zs]), w_min, w_max)\n"
                "   z_fused = w · zc + (1 - w) · zs",
                PURPLE_BG, PURPLE_BORDER, title_size=9, sub_size=7.5)

    draw_module(slide, 9.1, 5.75, 3.5, 1.15, "Theoretical Advantage",
                "Mitigates spatial boundary misclassification by decoupling\n"
                "pure spectral physics from spatial context semantics,\n"
                "vetoing inconsistent edge predictions.",
                WHITE, PURPLE_BORDER, title_size=9, sub_size=7.5)


# --------------------------------------------------------------------------- #
# SLIDE 4: INNOVATION 3 - RMPM 多原型记忆库与自适应对齐
# --------------------------------------------------------------------------- #
def build_slide_4(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Innovation 3: RMPM (Reliability-Guided Multi-Prototype Memory)",
               "MODULE 3 DETAILS",
               "Multi-Dimensional Reliability Evaluation, Multi-Subprototype Alignment & Collapse Guard (core/memory.py)")

    # 1. Multi-Dimensional Reliability Evaluation
    draw_card(slide, 0.5, 1.25, 3.8, 5.85, "1. Unified Sample Reliability Scoring", BLUE_BG, BLUE_BORDER)
    draw_module(slide, 0.7, 1.7, 3.4, 0.85, "1. Confidence & Margin Score",
                "c_i = max_c (p_i^c)\n"
                "m_i = p_i^(1) - p_i^(2) (Top1 - Top2 probability gap)\n"
                "Filters out ambiguous, low-certainty boundary pixels.",
                WHITE, BLUE_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 0.7, 2.65, 3.4, 0.95, "2. Cross-View Agreement (agr_view)",
                "Consensus across perturbations:\n"
                "• Student network current prediction\n"
                "• EMA Teacher network smooth prediction\n"
                "• Strong spectral perturbation view agreement",
                WHITE, BLUE_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 0.7, 3.7, 3.4, 0.95, "3. Spatial Consistency Agreement (agr_spatial)",
                "Uniformity filter over 8-connected neighborhood:\n"
                "agr_spatial = 1/|N_i| Σ_{j ∈ N_i} I(y_j == y_i)\n"
                "Vetoes isolated spatial classification noise.",
                WHITE, BLUE_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 0.7, 4.75, 3.4, 1.15, "Geometric Mean Reliability Fusion",
                "R_i = ( c_i · agr_view · agr_spatial )^(1/3)\n"
                "Balances confidence, temporal stability, and spatial regularity\n"
                "into a single unified reliability score R_i ∈ [0, 1].",
                BLUE_BG, BLUE_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 0.7, 6.0, 3.4, 0.9, "Cross-Epoch History Memory",
                "P_mem^(t) = β · P_mem^(t-1) + (1 - β) · P_ema\n"
                "Maintains stable moving probability bank to prevent\n"
                "pseudo-label flip oscillation during training.",
                WHITE, BLUE_BORDER, title_size=9, sub_size=7.5)

    # 2. Multi-Tier Gating & Selection Pipeline
    draw_card(slide, 4.55, 1.25, 4.25, 5.85, "2. Strict Multi-Tier Filtering Pipeline", GREEN_BG, GREEN_BORDER)
    draw_module(slide, 4.75, 1.7, 3.85, 0.75, "Tier 1: Dynamic Class Thresholds (τ_c)",
                "τ_c = τ_base · ( π_t(c) / π_s(c) )^0.25\n"
                "Dynamically adapts to running target prior distribution.",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 4.75, 2.55, 3.85, 0.75, "Tier 2: Cleanlab Label Noise Pruning",
                "cleanlab.pruning.get_noise_indices:\n"
                "Identifies and purges out-of-distribution noisy pseudo-labels.",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 4.75, 3.4, 3.85, 0.75, "Tier 3: Class-Balanced Top-K Quota",
                "Per-class maximum quota (K_max = 18)\n"
                "Prevents dominant land cover from swamping rare classes.",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 4.75, 4.25, 3.85, 0.85, "Tier 4: Class Starvation Rescue",
                "_min_class_quota_mask:\n"
                "Rescues starved classes with relaxed thresholds (conf - 0.03)\n"
                "if accepted samples < Q_min (e.g. Pavia Bitumen, HyRANK c10).",
                WHITE, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 4.75, 5.2, 3.85, 1.7, "Tier 5: Collapse Guard Protection",
                "_collapse_guard_mask:\n"
                "• Monitors running selection prior against uniform reference\n"
                "• If class dominance ratio > 1.45:\n"
                "  Extra Gate = min(0.055, 0.05 · log(ratio))\n"
                "  Dynamically increases reliability floor for dominant class\n"
                "• Prevents catastrophic single-class model collapse.",
                GREEN_BG, GREEN_BORDER, title_size=9.5, sub_size=7.5)

    # 3. Subprototype Bank & Alignment Losses
    draw_card(slide, 9.05, 1.25, 3.75, 5.85, "3. Subprototype Memory & Alignment", PURPLE_BG, PURPLE_BORDER)
    slide.shapes.add_picture(str(ASSET_DIR / "subproto_clusters.png"), Inches(9.75), Inches(1.7), width=Inches(2.35))

    draw_module(slide, 9.25, 3.25, 3.35, 1.15, "Target Multi-Subprototypes (K=3)",
                "Instead of single unimodal prototype:\n"
                "P_{t,k}^c ← (1 - γ) · P_{t,k}^c + γ · R_i · z_i\n"
                "Captures complex multimodal target intra-class variance.",
                WHITE, PURPLE_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 9.25, 4.5, 3.35, 1.05, "Source-Target Anchor Blending",
                "A^c = (1 - μ_mat) · Ps^c + μ_mat · Σ_k P_{t,k}^c\n"
                "μ_mat = clamp(1 - exp(-N / 20.0), 0.0, 0.65)\n"
                "Ensures smooth, stable progression from source to target anchors.",
                WHITE, PURPLE_BORDER, title_size=9.5, sub_size=7.5)

    draw_module(slide, 9.25, 5.65, 3.35, 1.25, "Downstream Alignment Losses",
                "• CCC: Class-Conditional Contrastive Alignment\n"
                "  pulls same-class features, pushes others away\n"
                "• RW-CMM: Reliability-Weighted Class-Mean Matching\n"
                "  L_mmd = || μ_s^c - Σ w_i · z_{t,i}^c ||_2^2\n"
                "Aligns reliable cross-domain feature distributions.",
                PURPLE_BG, PURPLE_BORDER, title_size=9.5, sub_size=7.5)


# --------------------------------------------------------------------------- #
# Main execution
# --------------------------------------------------------------------------- #
def main():
    print("[1/3] Pre-generating academic visual assets...")
    generate_assets()
    
    print("[2/3] Building PowerPoint presentation (4 slides)...")
    prs = create_deck()
    build_slide_1(prs)
    build_slide_2(prs)
    build_slide_3(prs)
    build_slide_4(prs)
    
    out_file = "RMPDA_Net_Framework_and_Innovations.pptx"
    prs.save(out_file)
    print(f"[3/3] Successfully saved: {out_file} (File size: {os.path.getsize(out_file)} bytes)")

if __name__ == "__main__":
    main()
