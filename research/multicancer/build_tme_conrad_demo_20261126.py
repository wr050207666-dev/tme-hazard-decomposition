from pathlib import Path
import base64
import os
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "TME_课程交付_20261126"
DEST = OUT / "展示材料"
FFMPEG = Path(r"D:\msys64\mingw64\bin\ffmpeg.exe")
WINDOWS = Path(os.environ["WINDIR"])
FONT = WINDOWS / "Fonts" / "arial.ttf"
BOLD = WINDOWS / "Fonts" / "arialbd.ttf"

SEGMENTS = [
    ("The research problem",
     "Why might two melanoma samples receive different risk scores?",
     "沿用/06_患者与细胞状态风险贡献热图.png",
     """A tumor sample contains malignant, immune, and stromal cells. In bulk RNA sequencing, the signals from those cells are mixed together. A survival model may give two samples different risk scores. For a cancer research team, the next question is often which cell states pushed each score up or down. Our prototype makes that question easier to investigate. It is built for research teams that already work with expression data and patient outcomes. In this demonstration, the interface shows a contribution for each cell state alongside the overall model score."""),
    ("From expression to a patient profile",
     "Reference cells → estimated weights → state contributions",
     "沿用/repetition_Cindex_AUC.png",
     """The analysis starts with seventy-one hundred and eighty-six reference cells and four hundred and fifty-five people from the skin melanoma cohort of The Cancer Genome Atlas. Both datasets use the same five thousand gene columns after alignment. We use the published scSurv approach to learn patterns from the reference cells and estimate their weights in each patient sample. We then use a set of twenty cell-state categories. A state's weight is multiplied by its fitted Cox coefficient. Adding the contributions reproduces the state model's score, so a researcher can verify the relationship between the chart and the score."""),
    ("Walk through one case",
     "Read the sign and magnitude for each state",
     "原型预览.png",
     """In the offline prototype a researcher selects an anonymized example or pastes a table containing twenty state names with their estimated fractions. The interface checks that all categories are present, that each fraction is valid, and that they sum to one. The plot places contributions that increase the model score on the right and contributions that decrease it on the left. The exact values are shown next to the bars. Another patient can have a similar total score with a different mix. For the report, a second chart shows exploratory gene associations with the model score. Each association is a hypothesis a researcher can follow up."""),
    ("What the validation supports",
     "Internal C-index 0.6375   |   Independent C-index 0.5285",
     "实验/P10_GSE91061/P10_独立队列生存曲线.png",
     """On the shared melanoma test split, the twenty-state model had a concordance index of about zero point six four. The original scSurv model and the broad cell-type model scored a little higher. In a separate cohort of fifty-one pretreatment patients, the concordance index was about zero point five three, and its uncertainty interval included random ranking. As a result, this is an exploratory research tool and should be evaluated as such. The next product milestone is to test whether a traceable chart reduces the time it takes a researcher to check a risk score and propose a biologically meaningful follow-up. Future validation needs additional independent cohorts."""),
]


def make_frame(title, subtitle, data, target):
    frame = Image.new("RGB", (1280, 720), "#f2f7f8")
    draw = ImageDraw.Draw(frame)
    draw.text((52, 32), title, font=ImageFont.truetype(BOLD, 42), fill="#102b43")
    draw.text((54, 86), subtitle, font=ImageFont.truetype(FONT, 25), fill="#116e69")
    with Image.open(data) as opened:
        figure = opened.convert("RGB")
        figure.thumbnail((1168, 538), Image.Resampling.LANCZOS)
        frame.paste(figure, ((1280 - figure.width) // 2, 132 + (538 - figure.height) // 2))
    draw.text((54, 683), "TME-HazardDecomp-scSurv   •   Research prototype   •   Synthetic English narration",
              font=ImageFont.truetype(FONT, 18), fill="#385368")
    frame.save(target)


def say_with_windows_voice(text, dest):
    speaker = """
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$speaker.SelectVoice('Microsoft Zira Desktop')
$speaker.Rate = -2
$speaker.SetOutputToWaveFile(DEST)
$speaker.Speak(SCRIPT)
$speaker.Dispose()
""".replace("DEST", "'" + str(dest).replace("'", "''") + "'")
    speaker = speaker.replace("SCRIPT", "'" + text.replace("'", "''") + "'")
    encoded = base64.b64encode(speaker.encode("utf-16le")).decode("ascii")
    subprocess.run(["powershell.exe", "-NoProfile", "-EncodedCommand", encoded], check=True)


def ffmpeg(*args):
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def main():
    DEST.mkdir(exist_ok=True)
    shots = []
    with tempfile.TemporaryDirectory(dir=DEST) as name:
        temporary = Path(name)
        clips = []
        for i, (title, subtitle, img, script) in enumerate(SEGMENTS, 1):
            still, speech, clip = [temporary / f"segment_{i}.{ext}" for ext in ("png", "wav", "mp4")]
            make_frame(title, subtitle, OUT / img, still)
            say_with_windows_voice(script, speech)
            ffmpeg("-loop", "1", "-framerate", "12", "-i", still, "-i", speech,
                   "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-ar", "44100", "-af", "apad=pad_dur=0.5", "-shortest", clip)
            clips.append(clip.name)
            shots.append(f"## {i}. {title}\n\nVisual: {subtitle}\n\n{script}\n")
        listing = temporary / "segments.txt"
        listing.write_text("\n".join(f"file '{clip}'" for clip in clips), encoding="utf-8")
        ffmpeg("-f", "concat", "-safe", 0, "-i", listing, "-c", "copy", "-movflags", "+faststart",
               DEST / "English_research_demo_draft.mp4")
    (DEST / "English_video_script.md").write_text(
        "# English research demo\n\nDraft narration for team review and recording.\n\n" +
        "\n".join(shots), encoding="utf-8")


if __name__ == "__main__":
    main()
