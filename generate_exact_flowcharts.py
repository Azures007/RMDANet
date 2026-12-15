# -*- coding: utf-8 -*-
"""Generate 100% exact, fully editable PPTX flowcharts for RMPDA-Net.

Reconstructs the two uploaded reference images with pixel-level layout matching:
  Slide 1: 图 1 RMPDA-Net 总体训练流程图 (RMPDA-Net Overall Training Framework)
  Slide 2: 图 2 RMPDA-Net 创新模块流程图 (RMPDA-Net Innovation Modules)
"""

import os
from pathlib import Path
import pptx
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml

ASSET_DIR = Path("extracted_assets")

# --------------------------------------------------------------------------- #
# Color Palette (Sampled directly from user's figures)
# --------------------------------------------------------------------------- #
# Badges & Headers
CLR_NAVY_TITLE = RGBColor(16, 53, 93)        # #10355D Dark Blue Header
CLR_BLUE_BADGE = RGBColor(43, 108, 176)      # #2B6CB0 RGRAT/RMPM Pill Badge
CLR_GREEN_BADGE = RGBColor(56, 115, 60)      # #38733C RGRAT Green Badge
CLR_PURPLE_BADGE = RGBColor(112, 48, 160)    # #7030A0 RMPM Purple Badge
CLR_KEY_CHEVRON = RGBColor(27, 54, 93)       # #1B365D Bottom ribbon chevron

# Fill Colors (Soft Academic Pastels)
CLR_CONTAINER_BG = RGBColor(248, 250, 253)  # #F8FAFD Outer card fill
CLR_BORDER_DASH  = RGBColor(140, 165, 190)  # #8CA5BE Outer dashed border

CLR_BLUE_BG     = RGBColor(220, 235, 252)   # #DCEBFC Light Blue Pill/Box
CLR_BLUE_BORDER = RGBColor(107, 156, 210)   # #6B9CD2 Blue border
CLR_BLUE_CARD   = RGBColor(235, 243, 252)   # #EBF3FC Labeled Source card

CLR_PEACH_BG     = RGBColor(254, 238, 225)  # #FEEFE1 Light Peach / Orange
CLR_PEACH_BORDER = RGBColor(245, 195, 155)  # #F5C39B Peach border
CLR_PEACH_CARD   = RGBColor(253, 238, 223)  # #FDEEDF Unlabeled Target card

CLR_GREEN_BG     = RGBColor(226, 242, 218)  # #E2F2DA Light Green Box
CLR_GREEN_BORDER = RGBColor(112, 173, 71)   # #70AD47 Green border
CLR_GREEN_PILL   = RGBColor(206, 232, 195)  # #CEE8C3 Gating Green Pill

CLR_PURPLE_BG     = RGBColor(229, 217, 242) # #E5D9F2 Light Purple Box
CLR_PURPLE_BORDER = RGBColor(154, 122, 191) # #9A7ABF Purple border

CLR_YELLOW_BG     = RGBColor(255, 245, 204) # #FFF5CC Light Yellow Update Box
CLR_YELLOW_BORDER = RGBColor(214, 182, 86)  # #D6B656 Yellow border

# Arrow Line Colors
CLR_SRC_ARROW  = RGBColor(31, 110, 212)     # Blue source path
CLR_TGT_ARROW  = RGBColor(225, 112, 20)     # Orange target path
CLR_REL_ARROW  = RGBColor(46, 139, 46)      # Green reliability path
CLR_LOSS_ARROW = RGBColor(112, 48, 160)     # Purple loss/opt path
CLR_TEXT_DARK  = RGBColor(20, 25, 35)       # Main text dark charcoal
WHITE          = RGBColor(255, 255, 255)

# Coordinate conversion: 1024x576 px -> 13.333x7.5 inches (76.8 px / inch)
def px(val):
    return Inches(val / 76.8)

# --------------------------------------------------------------------------- #
# Helper Functions for Precise OpenXML Drawing
# --------------------------------------------------------------------------- #
def draw_container(slide, x, y, w, h, bg_color=CLR_CONTAINER_BG, border_color=CLR_BORDER_DASH, is_dashed=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, px(x), px(y), px(w), px(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.2)
    shape.line.dash_style = pptx.enum.dml.MSO_LINE.DASH if is_dashed else pptx.enum.dml.MSO_LINE.SOLID
    return shape

def draw_pill(slide, x, y, w, h, text, bg_color=CLR_BLUE_BADGE, text_color=WHITE, font_size=9.5, is_bold=True, border_color=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, px(x), px(y), px(w), px(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = bg_color
    if border_color:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1.0)
    else:
        shape.line.fill.background()
    tf = shape.text_frame; tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]; p.text = text
    p.font.size = Pt(font_size); p.font.bold = is_bold; p.font.color.rgb = text_color
    p.alignment = PP_ALIGN.CENTER
    return shape

def draw_box(slide, x, y, w, h, text, bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8.5, is_bold=False, text_color=CLR_TEXT_DARK, shape_type=MSO_SHAPE.ROUNDED_RECTANGLE):
    shape = slide.shapes.add_shape(shape_type, px(x), px(y), px(w), px(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.0)
    tf = shape.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.bold = is_bold
        p.font.color.rgb = text_color
        p.alignment = PP_ALIGN.CENTER
    return shape

def draw_text(slide, x, y, w, h, text, font_size=9.0, is_bold=False, is_italic=False, text_color=CLR_TEXT_DARK, align=PP_ALIGN.CENTER):
    tb = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.01)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.bold = is_bold
        p.font.italic = is_italic
        p.font.color.rgb = text_color
        p.alignment = align
    return tb

def draw_line(slide, x1, y1, x2, y2, color=CLR_BLUE_BADGE, line_width=2.5):
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2)
    )
    connector.line.color.rgb = color
    connector.line.width = Pt(line_width)
    return connector

def draw_arrow(slide, x1, y1, x2, y2, color=CLR_SRC_ARROW, line_width=1.5, text=""):
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2)
    )
    connector.line.color.rgb = color
    connector.line.width = Pt(line_width)
    try:
        connector.line._ln.append(
            parse_xml('<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>')
        )
    except Exception:
        pass
    if text:
        cx, cy = (x1 + x2) / 2.0 - 30, (y1 + y2) / 2.0 - 10
        draw_text(slide, cx, cy, 60, 20, text, font_size=7.5, is_bold=True, text_color=color)
    return connector

def add_image(slide, path, x, y, w, h):
    p = Path(path)
    if p.exists():
        return slide.shapes.add_picture(str(p), px(x), px(y), width=px(w), height=px(h))
    return None

# --------------------------------------------------------------------------- #
# BUILD SLIDE 1: 图 1 RMPDA-Net 总体训练流程图
# --------------------------------------------------------------------------- #
def build_fig1(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # 1. Slide Title
    draw_text(slide, 250, 8, 524, 32, "RMPDA-Net Overall Training Framework", font_size=20, is_bold=True, text_color=CLR_NAVY_TITLE)
    # Right blue accent line
    draw_line(slide, 765, 24, 795, 24, CLR_BLUE_BADGE, line_width=2.5)

    # 2. Left Domain Cards
    # Labeled Source Domain
    draw_container(slide, 8, 48, 92, 185, bg_color=CLR_BLUE_CARD, border_color=CLR_BLUE_BORDER, is_dashed=False)
    draw_text(slide, 12, 54, 84, 40, "Labeled\nSource\nDomain", font_size=9.5, is_bold=True, text_color=CLR_NAVY_TITLE)
    add_image(slide, ASSET_DIR / "test_src_cube.png", 20, 118, 68, 72)
    draw_box(slide, 18, 196, 72, 28, "xs, ys", bg_color=WHITE, border_color=CLR_BLUE_BORDER, font_size=9.5, is_bold=True)

    # Unlabeled Target Domain
    draw_container(slide, 8, 252, 92, 175, bg_color=CLR_PEACH_CARD, border_color=CLR_PEACH_BORDER, is_dashed=False)
    draw_text(slide, 12, 258, 84, 40, "Unlabeled\nTarget\nDomain", font_size=9.5, is_bold=True, text_color=CLR_NAVY_TITLE)
    add_image(slide, ASSET_DIR / "test_tgt_cube.png", 20, 310, 68, 72)
    draw_box(slide, 18, 388, 72, 28, "xt", bg_color=WHITE, border_color=CLR_PEACH_BORDER, font_size=9.5, is_bold=True)

    # 3. Top Container: RGRAT
    draw_container(slide, 110, 44, 595, 168)
    draw_pill(slide, 130, 52, 60, 22, "RGRAT", bg_color=CLR_BLUE_BADGE)
    draw_text(slide, 205, 52, 330, 22, "Reliability-Guided Residual Amplitude Transfer", font_size=10, is_bold=True, is_italic=True, text_color=CLR_NAVY_TITLE, align=PP_ALIGN.LEFT)

    # RGRAT Inputs
    add_image(slide, ASSET_DIR / "test_xs_patch.png", 142, 80, 38, 38)
    draw_box(slide, 142, 120, 38, 20, "xs", bg_color=WHITE, border_color=CLR_BLUE_BORDER, font_size=9)
    add_image(slide, ASSET_DIR / "test_xt_patch.png", 142, 145, 38, 38)
    draw_box(slide, 142, 185, 38, 20, "xt", bg_color=WHITE, border_color=CLR_PEACH_BORDER, font_size=9)

    # FFT
    draw_box(slide, 202, 108, 48, 55, "FFT\n(Frequency\nDecomposition)", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7.5)
    draw_arrow(slide, 182, 130, 200, 130, CLR_SRC_ARROW)
    draw_arrow(slide, 182, 160, 200, 145, CLR_TGT_ARROW)

    # 4 Frequency components
    draw_box(slide, 272, 78, 108, 20, "source phase  φs", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)
    draw_box(slide, 272, 108, 108, 20, "source log-amplitude  As", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)
    draw_box(slide, 272, 138, 118, 24, "target EMA\nlog-amplitude reference  Āt", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=7.5)
    draw_box(slide, 272, 172, 108, 20, "low-frequency mask  Mlf", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)

    draw_arrow(slide, 250, 120, 270, 88, CLR_SRC_ARROW)
    draw_arrow(slide, 250, 130, 270, 118, CLR_SRC_ARROW)
    draw_arrow(slide, 250, 140, 270, 150, CLR_TGT_ARROW)
    draw_arrow(slide, 250, 150, 270, 182, CLR_SRC_ARROW)

    # 3 Reliability Cues
    draw_box(slide, 420, 78, 80, 24, "phase\ncoherence  Rφ", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=8)
    draw_box(slide, 420, 110, 80, 24, "energy\nreliability  Re", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=8)
    draw_box(slide, 420, 142, 80, 24, "amplitude\nsafety  Ra", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=8)

    draw_arrow(slide, 380, 88, 418, 88, CLR_SRC_ARROW)
    draw_arrow(slide, 380, 118, 418, 118, CLR_SRC_ARROW)
    draw_arrow(slide, 390, 150, 418, 154, CLR_TGT_ARROW)

    # Reliability Gating & iFFT
    draw_box(slide, 520, 98, 55, 65, "reliability-\nguided\ntransfer\ngate", bg_color=CLR_GREEN_PILL, border_color=CLR_GREEN_BORDER, font_size=8)
    draw_arrow(slide, 500, 90, 518, 115, CLR_REL_ARROW)
    draw_arrow(slide, 500, 122, 518, 130, CLR_REL_ARROW)
    draw_arrow(slide, 500, 154, 518, 145, CLR_REL_ARROW)
    draw_arrow(slide, 380, 182, 518, 155, CLR_SRC_ARROW)

    draw_box(slide, 595, 125, 32, 22, "iFFT", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8.5)
    draw_arrow(slide, 575, 135, 592, 135, CLR_REL_ARROW)
    # Long phase connection from φs to iFFT
    draw_arrow(slide, 380, 88, 595, 128, CLR_SRC_ARROW)

    # Styled Source Output
    draw_text(slide, 630, 82, 68, 24, "styled source\nxs_rgrat", font_size=8.5, is_bold=True, text_color=CLR_NAVY_TITLE)
    add_image(slide, ASSET_DIR / "test_styled_patch.png", 638, 110, 48, 50)
    draw_arrow(slide, 628, 135, 638, 135, CLR_SRC_ARROW)

    # 4. Center-Left Container: Shared Student / Teacher
    draw_container(slide, 110, 222, 595, 218)
    draw_pill(slide, 260, 226, 290, 24, "Shared Student Encoder / EMA Teacher", bg_color=CLR_BLUE_BADGE)

    # Inputs into Student
    draw_box(slide, 142, 252, 28, 18, "xs", bg_color=WHITE, border_color=CLR_BLUE_BORDER, font_size=8)
    draw_box(slide, 142, 278, 38, 18, "xs_rgrat", bg_color=WHITE, border_color=CLR_BLUE_BORDER, font_size=8)
    draw_box(slide, 142, 314, 28, 18, "xt_w", bg_color=WHITE, border_color=CLR_PEACH_BORDER, font_size=8)
    draw_box(slide, 142, 348, 28, 18, "xt_s", bg_color=WHITE, border_color=CLR_PEACH_BORDER, font_size=8)

    # Student Container
    draw_container(slide, 208, 254, 488, 102, bg_color=CLR_BLUE_CARD, border_color=CLR_BLUE_BORDER, is_dashed=False)
    draw_text(slide, 380, 254, 120, 18, "Student ( θ )", font_size=9.5, is_bold=True, text_color=CLR_NAVY_TITLE)

    # Student Modules
    draw_box(slide, 218, 275, 78, 35, "3D Local\nSpectral-Spatial\nEncoder", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7.5)
    draw_arrow(slide, 296, 292, 310, 292, CLR_SRC_ARROW)
    draw_box(slide, 310, 275, 52, 35, "2D\nSemantic\nResidual\nBlocks", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7.5)
    draw_arrow(slide, 362, 292, 376, 292, CLR_SRC_ARROW)
    draw_box(slide, 376, 277, 44, 32, "SS-\nMASPP", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8, is_bold=True)
    draw_arrow(slide, 420, 292, 434, 292, CLR_SRC_ARROW)
    draw_box(slide, 434, 277, 40, 32, "RCGP", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8, is_bold=True)
    draw_arrow(slide, 474, 292, 488, 292, CLR_SRC_ARROW)
    draw_box(slide, 488, 277, 50, 32, "context\nfeature  Fc", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)

    # Spectral bottom branch inside Student
    draw_text(slide, 240, 326, 95, 18, "center spectrum  x̄", font_size=8, is_bold=True, text_color=CLR_NAVY_TITLE)
    draw_arrow(slide, 335, 335, 355, 335, CLR_SRC_ARROW)
    draw_box(slide, 355, 324, 38, 22, "CSSE", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)
    draw_arrow(slide, 393, 335, 415, 335, CLR_SRC_ARROW)
    draw_box(slide, 415, 323, 52, 24, "spectral\nfeature  Fs", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)

    # CARF & Cosine Classifier
    draw_box(slide, 552, 288, 38, 28, "CARF", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8, is_bold=True)
    draw_arrow(slide, 538, 292, 550, 298, CLR_SRC_ARROW)
    draw_arrow(slide, 467, 335, 550, 305, CLR_SRC_ARROW)

    draw_arrow(slide, 590, 302, 602, 302, CLR_SRC_ARROW)
    draw_box(slide, 602, 286, 44, 32, "Cosine\nClassifier", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8)
    draw_arrow(slide, 646, 302, 658, 302, CLR_SRC_ARROW)
    draw_box(slide, 658, 286, 34, 32, "logits /\nembed\nzs, zt", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7)

    # EMA Teacher Update Arrow
    draw_arrow(slide, 445, 358, 445, 375, CLR_REL_ARROW, line_width=1.8, text="EMA Update")

    # EMA Teacher Container
    draw_container(slide, 208, 376, 488, 56, bg_color=CLR_PEACH_CARD, border_color=CLR_PEACH_BORDER, is_dashed=False)
    draw_text(slide, 380, 375, 120, 16, "EMA Teacher ( θ' )", font_size=9.5, is_bold=True, text_color=CLR_NAVY_TITLE)

    draw_box(slide, 218, 393, 78, 32, "3D Local\nSpectral-Spatial\nEncoder", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=7.5)
    draw_arrow(slide, 296, 408, 308, 408, CLR_TGT_ARROW)
    draw_box(slide, 308, 393, 52, 32, "2D\nSemantic\nResidual\nBlocks", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=7.5)
    draw_arrow(slide, 360, 408, 372, 408, CLR_TGT_ARROW)
    draw_box(slide, 372, 394, 44, 30, "SS-\nMASPP", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8, is_bold=True)
    draw_arrow(slide, 416, 408, 428, 408, CLR_TGT_ARROW)
    draw_box(slide, 428, 394, 40, 30, "RCGP", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8, is_bold=True)
    draw_arrow(slide, 468, 408, 502, 408, CLR_TGT_ARROW)
    draw_box(slide, 502, 394, 40, 30, "CARF", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=8)
    draw_arrow(slide, 542, 408, 562, 408, CLR_TGT_ARROW)
    draw_box(slide, 562, 394, 48, 30, "Cosine\nClassifier", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8)
    draw_arrow(slide, 610, 408, 625, 408, CLR_TGT_ARROW)
    draw_box(slide, 625, 393, 62, 32, "logits /\nembedding\nzt', pt'", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=7.5)

    # Input paths into encoders
    draw_arrow(slide, 172, 260, 215, 280, CLR_SRC_ARROW)
    draw_arrow(slide, 180, 286, 215, 290, CLR_SRC_ARROW)
    draw_arrow(slide, 172, 322, 215, 300, CLR_TGT_ARROW)
    draw_arrow(slide, 172, 356, 215, 408, CLR_TGT_ARROW)

    # 5. Right Container: RMPM
    draw_container(slide, 715, 44, 295, 396)
    draw_pill(slide, 725, 52, 65, 22, "RMPM", bg_color=CLR_BLUE_BADGE)
    draw_text(slide, 795, 50, 195, 26, "Reliability-guided\nMulti-Prototype Memory", font_size=9.5, is_bold=True, is_italic=True, text_color=CLR_NAVY_TITLE, align=PP_ALIGN.LEFT)

    # Top Inputs into RMPM
    draw_box(slide, 742, 85, 78, 28, "pt', zt'\n(teacher, target)", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=8)
    draw_box(slide, 845, 85, 78, 28, "pt, zt\n(student, target)", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)

    # Prototypes & Neighbors
    draw_box(slide, 725, 142, 65, 26, "source\nprototypes  Ps", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7.5)
    draw_box(slide, 802, 142, 80, 26, "target\nsub-prototypes  Pt", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7.5)
    draw_box(slide, 892, 142, 68, 26, "spatial\nneighbors N(xt)", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7.5)

    draw_arrow(slide, 780, 115, 760, 140, CLR_TGT_ARROW)
    draw_arrow(slide, 885, 115, 845, 140, CLR_TGT_ARROW)

    # Refinements
    draw_box(slide, 742, 185, 115, 22, "probability refinement", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=8)
    draw_arrow(slide, 760, 168, 775, 183, CLR_REL_ARROW)
    draw_arrow(slide, 835, 168, 815, 183, CLR_REL_ARROW)

    draw_box(slide, 885, 182, 68, 26, "spatial\nconsensus", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7.5)
    draw_arrow(slide, 925, 168, 922, 180, CLR_REL_ARROW)

    # Unified Reliability Rt
    draw_box(slide, 748, 230, 195, 36, "unified reliability  Rt\n(geometric mean of confidence, multi-view\nagreement, spatial agreement)", bg_color=CLR_GREEN_PILL, border_color=CLR_GREEN_BORDER, font_size=7.5, is_bold=True)
    draw_arrow(slide, 800, 208, 835, 228, CLR_REL_ARROW)
    draw_arrow(slide, 915, 208, 875, 228, CLR_REL_ARROW)

    # Class-balanced top-k
    draw_box(slide, 748, 282, 195, 26, "class-balanced top-k / clean mask /\ncollapse guard", bg_color=CLR_GREEN_PILL, border_color=CLR_GREEN_BORDER, font_size=7.5, is_bold=True)
    draw_arrow(slide, 845, 266, 845, 280, CLR_REL_ARROW)

    # Stable pseudo labels
    draw_box(slide, 760, 325, 175, 24, "stable pseudo labels  ŷt", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8.5, is_bold=True)
    draw_arrow(slide, 845, 308, 845, 323, CLR_REL_ARROW)

    # Splits from ŷt
    draw_box(slide, 742, 365, 85, 32, "weighted\npseudo loss", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8)
    draw_box(slide, 865, 365, 92, 32, "adaptive\nsource-target\nanchors", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8)
    draw_arrow(slide, 810, 350, 785, 363, CLR_LOSS_ARROW)
    draw_arrow(slide, 880, 350, 910, 363, CLR_LOSS_ARROW)

    # Update target sub-prototypes box
    draw_box(slide, 955, 230, 42, 45, "update\ntarget\nsub-\nproto", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7)
    draw_arrow(slide, 915, 363, 975, 276, CLR_REL_ARROW)
    draw_arrow(slide, 975, 228, 860, 170, CLR_REL_ARROW)

    # 6. Bottom Container: Optimization & Loss Families
    draw_container(slide, 220, 448, 615, 68)
    draw_pill(slide, 460, 444, 90, 18, "Optimization", bg_color=CLR_PURPLE_BADGE, font_size=8.5)

    # 4 Loss Cards
    losses = [
        ("L_sup", "source CE + RGRAT styled CE\n+ spectral aux CE", 228, 462, 140),
        ("L_align", "CCC + source metric\n+ CORAL + RW-CMM", 374, 462, 132),
        ("L_cons", "style pair + scale MI\n+ teacher soft consistency", 512, 462, 148),
        ("L_self", "weighted pseudo CE", 666, 462, 126),
    ]
    for title, desc, lx, ly, lw in losses:
        card = draw_box(slide, lx, ly, lw, 48, f"{title}\n{desc}", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7.5)
        # bold title
        card.text_frame.paragraphs[0].font.bold = True
        card.text_frame.paragraphs[0].font.size = Pt(8.5)

    # Connectors to Optimization
    draw_arrow(slide, 675, 320, 465, 446, CLR_LOSS_ARROW)
    draw_arrow(slide, 785, 400, 785, 446, CLR_LOSS_ARROW)

    # 7. Target Prediction Box
    draw_container(slide, 865, 448, 145, 68, bg_color=CLR_BLUE_CARD, border_color=CLR_BLUE_BORDER, is_dashed=False)
    draw_text(slide, 870, 450, 135, 24, "Target Prediction\n(HSI classification map)", font_size=8, is_bold=True, text_color=CLR_NAVY_TITLE)
    add_image(slide, ASSET_DIR / "test_pred_map.png", 905, 475, 62, 38)
    draw_arrow(slide, 836, 485, 864, 485, CLR_LOSS_ARROW)

    # 8. Legend Box (Bottom Left)
    draw_container(slide, 10, 448, 190, 68, bg_color=WHITE, border_color=CLR_BORDER_DASH, is_dashed=True)
    # Legend items
    draw_arrow(slide, 16, 458, 38, 458, CLR_SRC_ARROW)
    draw_text(slide, 40, 452, 150, 14, ": Source path (labeled)", font_size=7.5, align=PP_ALIGN.LEFT)

    draw_arrow(slide, 16, 472, 38, 472, CLR_TGT_ARROW)
    draw_text(slide, 40, 466, 150, 14, ": Target path (unlabeled)", font_size=7.5, align=PP_ALIGN.LEFT)

    draw_arrow(slide, 16, 486, 38, 486, CLR_REL_ARROW)
    draw_text(slide, 40, 480, 150, 14, ": Reliability / Memory operation", font_size=7.5, align=PP_ALIGN.LEFT)

    draw_arrow(slide, 16, 500, 38, 500, CLR_LOSS_ARROW)
    draw_text(slide, 40, 494, 150, 14, ": Loss / Optimization", font_size=7.5, align=PP_ALIGN.LEFT)

    # 9. Bottom Caption
    draw_text(slide, 300, 545, 424, 25, "图 1  RMPDA-Net 总体训练流程图", font_size=12, is_bold=True, text_color=CLR_TEXT_DARK)


# --------------------------------------------------------------------------- #
# BUILD SLIDE 2: 图 2 RMPDA-Net 创新模块流程图
# --------------------------------------------------------------------------- #
def build_fig2(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # 1. Slide Title
    draw_text(slide, 280, 6, 464, 32, "RMPDA-Net Innovation Modules", font_size=20, is_bold=True, text_color=CLR_NAVY_TITLE)
    draw_line(slide, 250, 22, 275, 22, CLR_BLUE_BADGE, line_width=2.5)
    draw_line(slide, 745, 22, 770, 22, CLR_BLUE_BADGE, line_width=2.5)

    # ----------------------------------------------------------------------- #
    # ROW 1: RGRAT
    # ----------------------------------------------------------------------- #
    draw_container(slide, 8, 40, 1008, 172)
    draw_pill(slide, 20, 46, 68, 22, "RGRAT", bg_color=CLR_GREEN_BADGE, font_size=10)
    draw_text(slide, 98, 46, 260, 22, "可靠性引导的残差幅度迁移", font_size=10.5, is_bold=True, text_color=CLR_NAVY_TITLE, align=PP_ALIGN.LEFT)

    # Inputs S & T
    draw_box(slide, 25, 82, 58, 22, "S (source)", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)
    add_image(slide, ASSET_DIR / "im2_s_patch.png", 90, 75, 45, 45)
    draw_arrow(slide, 84, 93, 89, 93, CLR_SRC_ARROW)

    draw_box(slide, 25, 140, 58, 22, "T (target)", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8)
    add_image(slide, ASSET_DIR / "im2_t_patch.png", 90, 132, 45, 45)
    draw_arrow(slide, 84, 151, 89, 151, CLR_TGT_ARROW)

    # FFT
    draw_box(slide, 175, 108, 42, 32, "FFT", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=9, is_bold=True)
    draw_arrow(slide, 137, 95, 174, 115, CLR_SRC_ARROW)
    draw_arrow(slide, 137, 150, 174, 132, CLR_TGT_ARROW)

    # Splitting into φs, As, Ãt
    draw_box(slide, 250, 72, 108, 24, "φs\n(source phase)", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)
    draw_box(slide, 250, 112, 108, 24, "As\n(source amplitude)", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8)
    draw_box(slide, 250, 152, 108, 24, "Ãt\n(target EMA amplitude)", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=8)

    draw_arrow(slide, 218, 118, 248, 84, CLR_SRC_ARROW)
    draw_arrow(slide, 218, 124, 248, 124, CLR_SRC_ARROW)
    draw_arrow(slide, 218, 130, 248, 164, CLR_TGT_ARROW)

    # Reliability Cues container
    draw_container(slide, 390, 88, 130, 82, bg_color=WHITE, border_color=CLR_BORDER_DASH, is_dashed=True)
    draw_text(slide, 400, 86, 110, 16, "Reliability Cues", font_size=8.5, is_bold=True, is_italic=True, text_color=CLR_TEXT_DARK)
    draw_box(slide, 402, 104, 106, 18, "phase coherence", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7.5)
    draw_box(slide, 402, 125, 106, 22, "spectral energy\nreliability", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7.0)
    draw_box(slide, 402, 150, 106, 18, "amplitude safety", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7.5)

    draw_arrow(slide, 359, 84, 400, 108, CLR_SRC_ARROW)
    draw_arrow(slide, 359, 124, 400, 134, CLR_SRC_ARROW)
    draw_arrow(slide, 359, 164, 400, 158, CLR_TGT_ARROW)

    # Low frequency mask & Gate
    draw_box(slide, 545, 80, 95, 24, "low-frequency mask\nMlf", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7.5)
    draw_pill(slide, 580, 128, 24, 24, "⊗", bg_color=WHITE, text_color=CLR_TEXT_DARK, font_size=12, border_color=CLR_BLUE_BORDER)
    draw_arrow(slide, 521, 132, 578, 138, CLR_REL_ARROW)
    draw_arrow(slide, 592, 105, 592, 126, CLR_SRC_ARROW)

    draw_arrow(slide, 606, 140, 625, 140, CLR_REL_ARROW)
    draw_box(slide, 626, 125, 68, 30, "transfer gate\nG", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=8, is_bold=True)

    # Residual Amplitude Update
    draw_arrow(slide, 695, 140, 715, 140, CLR_REL_ARROW)
    draw_box(slide, 716, 114, 122, 50, "residual\namplitude update\nAs' = As + G · (Ãt - As)", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=8, is_bold=True)

    # iFFT
    draw_box(slide, 860, 108, 42, 32, "iFFT", bg_color=WHITE, border_color=CLR_BORDER_DASH, font_size=9, is_bold=True)
    draw_arrow(slide, 839, 138, 858, 130, CLR_REL_ARROW)
    draw_arrow(slide, 359, 84, 880, 106, CLR_SRC_ARROW)  # φs to iFFT long wire

    # S' Output
    draw_arrow(slide, 903, 124, 925, 124, CLR_SRC_ARROW)
    draw_text(slide, 920, 65, 85, 22, "S'\n(styled source)", font_size=8.5, is_bold=True, text_color=CLR_NAVY_TITLE)
    add_image(slide, ASSET_DIR / "im2_s_prime_clean.png", 926, 92, 45, 55)

    # Note at bottom
    draw_pill(slide, 255, 190, 520, 18, "Note: RGRAT preserves the source phase while transferring only safe low-frequency target style.", bg_color=CLR_BLUE_CARD, text_color=CLR_NAVY_TITLE, font_size=8, is_bold=False, border_color=CLR_BLUE_BORDER)

    # ----------------------------------------------------------------------- #
    # ROW 2: DRSE
    # ----------------------------------------------------------------------- #
    draw_container(slide, 8, 220, 1008, 155)
    draw_pill(slide, 20, 224, 68, 22, "DRSE", bg_color=CLR_BLUE_BADGE, font_size=10)
    draw_text(slide, 98, 224, 260, 22, "双分支可靠性谱空编码器", font_size=10.5, is_bold=True, text_color=CLR_NAVY_TITLE, align=PP_ALIGN.LEFT)

    # Input HSI Cube
    add_image(slide, ASSET_DIR / "im2_hsi_cube.png", 22, 258, 62, 68)

    # Branch Split
    draw_box(slide, 110, 254, 52, 24, "Context\nbranch", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7.5)
    draw_box(slide, 110, 312, 52, 24, "Spectral\nbranch", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7.5)
    draw_arrow(slide, 85, 280, 108, 266, CLR_SRC_ARROW)
    draw_arrow(slide, 85, 298, 108, 322, CLR_SRC_ARROW)

    # Context Branch flow
    draw_arrow(slide, 163, 266, 178, 266, CLR_SRC_ARROW)
    draw_box(slide, 178, 252, 68, 30, "3D Local\nSpectral-Spatial\nEncoder", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7)
    draw_arrow(slide, 247, 266, 262, 266, CLR_SRC_ARROW)
    draw_box(slide, 262, 252, 58, 30, "2D Residual\nSemantic\nBlocks", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7)

    # SS-MASPP Submodule
    draw_container(slide, 345, 236, 165, 68, bg_color=WHITE, border_color=CLR_BORDER_DASH, is_dashed=True)
    draw_text(slide, 370, 234, 110, 16, "SS-MASPP", font_size=8, is_bold=True, text_color=CLR_NAVY_TITLE)
    draw_box(slide, 350, 250, 36, 12, "1×1", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_box(slide, 350, 263, 36, 12, "3×3 d=1", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_box(slide, 350, 276, 36, 12, "3×3 d=2", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_box(slide, 350, 289, 36, 12, "3×3 d=3", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_box(slide, 396, 262, 40, 26, "adaptive\nselector", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7)
    draw_arrow(slide, 387, 275, 395, 275, CLR_SRC_ARROW)
    draw_arrow(slide, 437, 275, 447, 275, CLR_SRC_ARROW)
    draw_box(slide, 448, 265, 30, 20, "fusion", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7.5)
    draw_arrow(slide, 321, 266, 348, 275, CLR_SRC_ARROW)

    # RCGP Submodule
    draw_container(slide, 528, 236, 142, 68, bg_color=WHITE, border_color=CLR_BORDER_DASH, is_dashed=True)
    draw_text(slide, 560, 234, 70, 16, "RCGP", font_size=8, is_bold=True, text_color=CLR_NAVY_TITLE)
    draw_box(slide, 534, 250, 88, 14, "global descriptor", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_box(slide, 534, 265, 88, 14, "center descriptor", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=6.5)
    draw_box(slide, 534, 280, 88, 20, "center-guided\nattention descriptor", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=6.0)
    draw_pill(slide, 638, 264, 18, 18, "⊕", bg_color=WHITE, text_color=CLR_TEXT_DARK, font_size=10, border_color=CLR_BLUE_BORDER)
    draw_arrow(slide, 479, 275, 532, 275, CLR_SRC_ARROW)
    draw_arrow(slide, 623, 273, 636, 273, CLR_SRC_ARROW)

    # Spectral Branch flow
    draw_arrow(slide, 163, 324, 180, 324, CLR_SRC_ARROW)
    draw_box(slide, 180, 310, 52, 28, "center pixel\nspectrum", bg_color=WHITE, border_color=CLR_BORDER_DASH, font_size=7)
    add_image(slide, ASSET_DIR / "im2_spectrum_clean.png", 236, 312, 34, 24)

    # CSSE Submodule
    draw_container(slide, 295, 302, 348, 62, bg_color=WHITE, border_color=CLR_BORDER_DASH, is_dashed=True)
    draw_text(slide, 302, 300, 50, 16, "CSSE", font_size=8, is_bold=True, text_color=CLR_NAVY_TITLE)
    draw_box(slide, 302, 318, 38, 20, "raw\nspectrum", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_arrow(slide, 341, 328, 350, 328, CLR_SRC_ARROW)
    draw_box(slide, 351, 318, 45, 20, "1st\nderivative", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_arrow(slide, 397, 328, 406, 328, CLR_SRC_ARROW)
    draw_box(slide, 407, 318, 45, 20, "2nd\nderivative", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=6.5)
    draw_arrow(slide, 453, 328, 462, 328, CLR_SRC_ARROW)
    draw_box(slide, 463, 318, 45, 20, "amplitude\n(optional)", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=6.5)
    draw_arrow(slide, 509, 328, 522, 328, CLR_SRC_ARROW)
    draw_box(slide, 523, 318, 45, 20, "projection", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7)
    draw_arrow(slide, 569, 328, 584, 328, CLR_SRC_ARROW)
    draw_box(slide, 585, 317, 45, 24, "spectral\nfeature", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7)
    draw_arrow(slide, 275, 326, 294, 328, CLR_SRC_ARROW)

    # CARF Fusion Submodule
    draw_container(slide, 690, 236, 168, 126, bg_color=WHITE, border_color=CLR_PURPLE_BORDER, is_dashed=True)
    draw_text(slide, 750, 234, 60, 16, "CARF", font_size=8.5, is_bold=True, is_italic=True, text_color=CLR_PURPLE_BADGE)
    draw_box(slide, 698, 256, 48, 24, "context\nfeature  Fc", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7)
    draw_box(slide, 698, 308, 48, 24, "spectral\nfeature  Fs", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7)

    draw_arrow(slide, 657, 273, 696, 268, CLR_SRC_ARROW)
    draw_arrow(slide, 631, 328, 696, 320, CLR_SRC_ARROW)

    draw_box(slide, 755, 252, 65, 20, "branch\nconfidence", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_box(slide, 755, 276, 65, 20, "representation\nagreement", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=6.5)
    draw_box(slide, 755, 300, 65, 20, "adaptive\nfusion weight", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=6.5)

    draw_arrow(slide, 747, 268, 754, 262, CLR_SRC_ARROW)
    draw_arrow(slide, 747, 320, 754, 310, CLR_SRC_ARROW)

    draw_pill(slide, 830, 280, 18, 18, "⊕", bg_color=WHITE, text_color=CLR_TEXT_DARK, font_size=10, border_color=CLR_PURPLE_BORDER)
    draw_arrow(slide, 821, 289, 829, 289, CLR_SRC_ARROW)

    # Final Classifier
    draw_arrow(slide, 849, 289, 874, 289, CLR_SRC_ARROW)
    draw_box(slide, 875, 274, 42, 30, "cosine\nclassifier", bg_color=WHITE, border_color=CLR_TEXT_DARK, font_size=7.5)
    draw_arrow(slide, 918, 289, 936, 289, CLR_SRC_ARROW)
    draw_box(slide, 937, 268, 58, 42, "final\nembedding /\nlogits", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=8, is_bold=True)

    # ----------------------------------------------------------------------- #
    # ROW 3: RMPM
    # ----------------------------------------------------------------------- #
    draw_container(slide, 8, 385, 1008, 115)
    draw_pill(slide, 20, 389, 68, 22, "RMPM", bg_color=CLR_PURPLE_BADGE, font_size=10)
    draw_text(slide, 98, 389, 260, 22, "可靠性多原型记忆", font_size=10.5, is_bold=True, text_color=CLR_NAVY_TITLE, align=PP_ALIGN.LEFT)

    # Left: Prototypes Bank
    draw_container(slide, 40, 416, 128, 52, bg_color=WHITE, border_color=CLR_BORDER_DASH, is_dashed=True)
    draw_text(slide, 42, 417, 124, 15, "source prototypes  Ps", font_size=7.5, is_bold=True)
    # Colored dots for source
    dots_c = [CLR_BLUE_BORDER, CLR_GREEN_BORDER, CLR_YELLOW_BORDER, CLR_BORDER_DASH]
    for idx, c in enumerate(dots_c):
        draw_pill(slide, 55 + idx * 24, 432, 10, 10, "", bg_color=c)

    draw_text(slide, 42, 444, 124, 15, "target sub-prototypes  Pt", font_size=7.5, is_bold=True)
    dots_t = [CLR_PEACH_BORDER, CLR_PURPLE_BORDER, CLR_GREEN_BORDER, CLR_BORDER_DASH]
    for idx, c in enumerate(dots_t):
        draw_pill(slide, 55 + idx * 24, 456, 10, 10, "", bg_color=c)

    # 4 Inputs
    draw_box(slide, 208, 404, 122, 15, "teacher prob.  pw (weak view)", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=6.5)
    draw_box(slide, 208, 421, 122, 15, "student prob.  p (student)", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=6.5)
    draw_box(slide, 208, 438, 122, 15, "strong-view consistency", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=6.5)
    draw_box(slide, 208, 455, 122, 15, "spatial neighbors  N(x)", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=6.5)

    # Reliability Estimation container
    draw_container(slide, 386, 398, 160, 58, bg_color=WHITE, border_color=CLR_BORDER_DASH, is_dashed=True)
    draw_text(slide, 410, 398, 120, 14, "Reliability Estimation", font_size=8, is_bold=True, is_italic=True, text_color=CLR_TEXT_DARK)
    draw_box(slide, 396, 413, 115, 13, "confidence", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=6.5)
    draw_box(slide, 396, 427, 115, 13, "multi-view agreement", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=6.5)
    draw_box(slide, 396, 441, 115, 13, "spatial agreement", bg_color=CLR_PEACH_BG, border_color=CLR_PEACH_BORDER, font_size=6.5)

    draw_arrow(slide, 331, 412, 395, 418, CLR_TGT_ARROW)
    draw_arrow(slide, 331, 428, 395, 433, CLR_TGT_ARROW)
    draw_arrow(slide, 331, 445, 395, 435, CLR_TGT_ARROW)
    draw_arrow(slide, 331, 462, 395, 447, CLR_TGT_ARROW)

    draw_pill(slide, 526, 428, 15, 15, "⊗", bg_color=WHITE, text_color=CLR_TEXT_DARK, font_size=9, border_color=CLR_GREEN_BORDER)
    draw_arrow(slide, 512, 435, 525, 435, CLR_REL_ARROW)

    # Unified reliability r
    draw_arrow(slide, 542, 435, 565, 435, CLR_REL_ARROW)
    draw_box(slide, 566, 421, 58, 28, "unified\nreliability\nr", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7.5, is_bold=True)

    # Class-balanced top-k
    draw_arrow(slide, 625, 435, 650, 435, CLR_REL_ARROW)
    draw_box(slide, 651, 421, 75, 28, "class-balanced\ntop-k selection", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=7.5, is_bold=True)

    # Stable pseudo labels
    draw_arrow(slide, 727, 435, 755, 435, CLR_REL_ARROW)
    draw_box(slide, 756, 421, 68, 28, "stable\npseudo labels\nŷ", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7.5, is_bold=True)

    # Weighted pseudo CE
    draw_arrow(slide, 825, 435, 855, 435, CLR_LOSS_ARROW)
    draw_box(slide, 856, 420, 72, 30, "weighted\npseudo CE\nL_pce", bg_color=CLR_PURPLE_BG, border_color=CLR_PURPLE_BORDER, font_size=7.5, is_bold=True)

    # Feedback Loop below
    draw_box(slide, 275, 478, 115, 16, "prototype refinement", bg_color=CLR_BLUE_BG, border_color=CLR_BLUE_BORDER, font_size=7)
    draw_arrow(slide, 391, 486, 430, 486, CLR_REL_ARROW)
    draw_box(slide, 431, 478, 145, 16, "adaptive source-target anchors", bg_color=CLR_YELLOW_BG, border_color=CLR_YELLOW_BORDER, font_size=7)
    draw_arrow(slide, 577, 486, 620, 486, CLR_REL_ARROW)
    draw_box(slide, 621, 478, 120, 16, "probability refinement", bg_color=CLR_GREEN_BG, border_color=CLR_GREEN_BORDER, font_size=7)
    draw_arrow(slide, 742, 486, 790, 452, CLR_REL_ARROW)

    # ----------------------------------------------------------------------- #
    # ROW 4: Key contributions Ribbon
    # ----------------------------------------------------------------------- #
    draw_pill(slide, 8, 508, 150, 28, "Key contributions", bg_color=CLR_KEY_CHEVRON, text_color=WHITE, font_size=10, is_bold=True)

    draw_pill(slide, 165, 508, 150, 28, "RGRAT for safe style transfer", bg_color=CLR_GREEN_BG, text_color=CLR_TEXT_DARK, font_size=8, border_color=CLR_GREEN_BORDER)
    draw_pill(slide, 322, 508, 155, 28, "SS-MASPP for adaptive\nscale selection", bg_color=CLR_YELLOW_BG, text_color=CLR_TEXT_DARK, font_size=8, border_color=CLR_YELLOW_BORDER)
    draw_pill(slide, 484, 508, 155, 28, "RCGP for center-aware\npooling", bg_color=CLR_PEACH_BG, text_color=CLR_TEXT_DARK, font_size=8, border_color=CLR_PEACH_BORDER)
    draw_pill(slide, 646, 508, 155, 28, "CARF for reliability\nfusion", bg_color=CLR_PURPLE_BG, text_color=CLR_TEXT_DARK, font_size=8, border_color=CLR_PURPLE_BORDER)
    draw_pill(slide, 808, 508, 155, 28, "RMPM for reliable\nself-training", bg_color=CLR_BLUE_BG, text_color=CLR_TEXT_DARK, font_size=8, border_color=CLR_BLUE_BORDER)

    # Bottom Caption
    draw_text(slide, 300, 545, 424, 25, "图 2  RMPDA-Net 创新模块流程图", font_size=12, is_bold=True, text_color=CLR_TEXT_DARK)


# --------------------------------------------------------------------------- #
# Main Execution
# --------------------------------------------------------------------------- #
def main():
    print("[1/2] Building 100% exact PPTX flowcharts...")
    prs = pptx.Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_fig1(prs)
    build_fig2(prs)

    out_file = "RMPDA_Net_Exact_Flowcharts.pptx"
    prs.save(out_file)
    print(f"[2/2] Saved exact flowcharts to: {out_file} ({os.path.getsize(out_file)} bytes)")

if __name__ == "__main__":
    main()
