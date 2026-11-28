from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
import os
import shutil

src = os.path.join(os.path.expanduser("~"), "Desktop", "11.8.pptx")
backup = os.path.join(os.path.expanduser("~"), "Desktop", "11.8_backup_before_pycharm.pptx")
shutil.copy2(src, backup)

prs = Presentation(src)


def set_run_font(run, size=16, bold=False, color=(192, 0, 0)):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(*color)
    run.font.name = "Calibri"


def add_note(slide, text, left, top, width, height, size=15):
    box = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    for r in list(p.runs):
        r.text = ""
    run = p.add_run()
    run.text = text
    set_run_font(run, size=size, bold=True, color=(192, 0, 0))
    return box


# Slide 4: install tip
slide4 = prs.slides[3]
add_note(
    slide4,
    "Tip: After installation, set PyCharm to use the conda environment you created earlier "
    "(replace the example names in screenshots with your own env name), not the default base.",
    left=2700000,
    top=5150000,
    width=9000000,
    height=550000,
    size=13,
)

# Slide 5: Create a new project
slide5 = prs.slides[4]
add_note(
    slide5,
    "Note: Choose Existing interpreter, then select the conda environment YOU created "
    "(replace pytorch / pytorch_gpu in the screenshot with your own env name).",
    left=260219,
    top=5750000,
    width=11208468,
    height=700000,
    size=14,
)

# Slide 7: Configure interpreter
slide7 = prs.slides[6]
title = slide7.shapes[1]
tf = title.text_frame

p2 = tf.add_paragraph()
run = p2.add_run()
run.text = (
    "Select the conda environment you created yourself "
    "(replace the screenshot examples with your own env name / path)."
)
set_run_font(run, size=15, bold=True, color=(192, 0, 0))

p3 = tf.add_paragraph()
run = p3.add_run()
run.text = (
    "Screenshots are examples only — ignore names like pytorch / pytorch_gpu; "
    "use your own environment instead."
)
set_run_font(run, size=13, bold=False, color=(192, 0, 0))

add_note(
    slide7,
    "Use your own conda env. Example path pattern: ...\\anaconda\\envs\\<your_env_name>\\python.exe",
    left=260219,
    top=6000000,
    width=11208468,
    height=500000,
    size=14,
)

prs.save(src)
print("saved", src)
print("backup", backup)
