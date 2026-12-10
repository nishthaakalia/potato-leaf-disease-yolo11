/* Potato leaf disease explorer (data from web/data.js, produced by run.py). */
const R = RESULTS, M = R.metrics, H = R.training.history, N = R.classes, nice = s => s.replace("_", " ");
kpis($("#kpis"), [
  { label: "held-out test top-1", value: fmtPct(M.test_top1, 2), note: `${M.test_images - M.misclassified} of ${M.test_images} test images correct` },
  { label: "test macro-F1", value: fmt(M.test_macro_f1, 3) },
  { label: "validation top-1 (final epoch)", value: fmtPct(M.val_top1_final_epoch, 2) },
  { label: "CPU inference per image", value: fmt(M.cpu_ms_per_image, 1) + " ms", note: "Ultralytics predict, single image" },
  { label: "images (near-duplicate pairs)", value: fmtInt(R.audit.images), note: `${R.audit.near_duplicate_pairs} near-duplicate pair; 0 groups cross splits` },
]);
lineChart($("#curve"), [{ name: "val top-1", color: "#1F3A8A", points: H.map(h => [h.epoch, h["metrics/accuracy_top1"]]) }], { xlabel: "epoch", ylabel: "validation top-1", ymin: 0.95, ymax: 1, yd: 3 });
table($("#histTable"), ["Epoch", "Train loss", "Val loss", "Val top-1"], H.map(h => [h.epoch, fmt(h["train/loss"], 4), fmt(h["val/loss"], 4), fmtPct(h["metrics/accuracy_top1"], 2)]));
heatmap($("#cm"), N.map(n => "True " + nice(n)), N.map(n => "Pred " + nice(n)), M.confusion_matrix, { cw: 110, l: 130, vfmt: v => fmtInt(v) });
table($("#pc"), ["Class", "Precision", "Recall", "F1", "Test images"], N.map(n => { const p = M.per_class[n]; return [nice(n), fmt(p.precision, 3), fmt(p.recall, 3), fmt(p["f1-score"], 3), p.support]; }));
function drawGal() {
  const f = $("#gF").value, cam = $("#gCam").checked;
  const rows = R.gallery.filter(g => f === "all" || (f === "wrong" ? !g.correct : g.true === f));
  $("#gal").innerHTML = rows.map(g => `<div class="tile${g.correct ? "" : " bad"}" data-f="${g.file}" data-cam="${cam ? 1 : 0}"><img src="web/${cam ? "cams" : "samples"}/${g.file}" alt="${nice(g.true)} leaf, predicted ${nice(g.pred)}"><div class="cap"><b>${nice(g.pred)}</b> ${fmtPct(g.confidence, 1)}<br><span class="kn">true: ${nice(g.true)}</span> ${g.correct ? "" : '<span class="pill red">miss</span>'}</div></div>`).join("") || "<p>No samples.</p>";
  [...document.querySelectorAll(".tile")].forEach(t => t.onclick = () => { const c = t.dataset.cam === "1" ? 0 : 1; t.dataset.cam = c; t.querySelector("img").src = `web/${c ? "cams" : "samples"}/${t.dataset.f}`; });
}
$("#gF").onchange = drawGal; $("#gCam").onchange = drawGal; drawGal();
