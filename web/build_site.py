"""Regenerate index.html (run after run.py)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
import sitegen  # noqa: E402

BODY = """
<section id="overview"><h2>Results<small>YOLO11n-cls fine-tuned for 5 epochs at 224 px on CPU; held-out test set never seen in training or model selection</small></h2><div class="grid" id="kpis"></div></section>
<section id="training"><h2>Training<small>Per-epoch validation top-1 and losses from the Ultralytics run log</small></h2><div id="curve"></div><div id="histTable"></div></section>
<section id="evaluation"><h2>Held-out test evaluation<small>Confusion matrix and per-class metrics</small></h2><div class="figs"><div id="cm"></div><div id="pc"></div></div></section>
<section id="gallery"><h2>Sample predictions with Grad-CAM<small>Test images; Grad-CAM on the last backbone block (7×7 grid, upsampled). Click a card to toggle the heatmap.</small></h2>
<div class="controls"><label>Show <select id="gF"><option value="all">All samples</option><option value="wrong">Misclassified only</option><option value="Early_Blight">True: Early blight</option><option value="Late_Blight">True: Late blight</option><option value="Healthy">True: Healthy</option></select></label>
<label><input type="checkbox" id="gCam" checked> Grad-CAM overlay</label></div><div class="gal" id="gal"></div></section>
<section id="data"><h2>Data and method</h2><ul>
<li><b>Data</b>: the three potato classes of PlantVillage (Early blight 1,000, Late blight 1,000, Healthy 152 images; lab-style photos on plain backgrounds).</li>
<li><b>Leakage check</b>: 64-bit difference hashes on every image, near-duplicates (Hamming distance ≤ 4) grouped, and a stratified <b>group</b> split 70/15/15 so no near-duplicate group crosses splits.</li>
<li><b>Model</b>: ImageNet-pretrained YOLO11n-cls (1.5M parameters), Ultralytics defaults (AdamW, auto learning rate), seed 42, deterministic CPU training.</li>
<li><b>Limitations</b>: PlantVillage images are taken under controlled conditions, so accuracy on field photos will be lower. Healthy has only 23 test images. Results come from a single seed.</li></ul>
<div class="figs"><figure><img src="outputs/figures/training_curves.png" alt="Training and validation curves" loading="lazy"><figcaption>Training curves</figcaption></figure>
<figure><img src="outputs/figures/confusion_matrix.png" alt="Held-out test confusion matrix" loading="lazy"><figcaption>Test confusion matrix</figcaption></figure>
<figure><img src="outputs/figures/yolo_train_batch0.jpg" alt="Augmented training batch from Ultralytics" loading="lazy"><figcaption>Augmented training batch</figcaption></figure></div></section>
<section id="run"><h2>Run it yourself</h2><pre><code>git clone https://github.com/nishthaakalia/potato-leaf-disease-yolo11
cd potato-leaf-disease-yolo11
pip install -r requirements.txt
python run.py      # fetches the potato images (~40 MB), audits, splits, trains 5 epochs on CPU (~1 min), evaluates, writes outputs/
pytest -q</code></pre></section>
"""

sitegen.build(
    ROOT, "potato-leaf-disease-yolo11", "Potato Leaf Disease Classification with YOLO11",
    "Early blight, late blight or healthy? A YOLO11 nano classifier fine-tuned on PlantVillage potato leaves, with a leakage-checked split, held-out testing and Grad-CAM explanations.",
    "computer vision, plant disease detection, potato leaf disease, YOLO11, Ultralytics, image classification, transfer learning, Grad-CAM, explainable AI, PlantVillage, agriculture AI, deep learning",
    "Potato leaf disease classification with YOLO11 (Ultralytics): early blight, late blight and healthy leaves from PlantVillage, leakage-checked split, held-out test metrics and Grad-CAM explanations. By Nishtha Kalia.",
    [("overview", "Results"), ("training", "Training"), ("evaluation", "Evaluation"), ("gallery", "Gallery"), ("data", "Method"), ("run", "Run it")],
    BODY,
    "Computer vision project completed during the IIT Ropar × NIELIT Ropar 6-Month Industrial Training and Certification Program in AI &amp; ML.",
    "Data: PlantVillage potato subset; the PlantVillage leaf images are published under CC0 1.0 on Mendeley Data (<a href='https://doi.org/10.17632/tywbtsjrjv.1'>doi:10.17632/tywbtsjrjv.1</a>). Images are fetched from the public PlantVillage-Dataset GitHub mirror at a pinned commit and are not redistributed here. Model: Ultralytics YOLO11 (AGPL-3.0).",
)
p = ROOT / "index.html"
s = p.read_text()
research = json.loads((ROOT / "web" / "research.json").read_text())
s = s.replace('<p class="series">Industry Experience Series</p>', '<p class="series">Research &amp; Computer Vision Projects</p>')
s = s.replace("Related projects: Industry Experience Series<small>Independent projects, each demonstrating the skills from one role on my resume.</small>",
              "Related research and computer vision projects<small>Also completed during the IIT Ropar × NIELIT Ropar AI &amp; ML programme.</small>")
s = s.replace('<a href="#related">Series</a>', '<a href="#related">Related</a>')
s = s.replace(s[s.index("const CLUSTER = "):s.index("; const SELF")], "const CLUSTER = " + json.dumps(research))
s = s.replace("<i>Skills from: ${p.role}</i>", "<i>${p.role}</i>")
p.write_text(s)
print("index.html written")
