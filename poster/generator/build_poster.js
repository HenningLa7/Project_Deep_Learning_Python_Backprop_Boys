// Builds the poster (120 x 70 cm, one PowerPoint slide) from aggregate results only.
//
// Layout, left to right:
//   column 1  short summary, theoretical and practical background, the dataset (video -> Whisper -> transcripts -> X | y)
//   middle    REPLICATION AND OUR TWIST in three stacked steps, each on a white card:
//               1 fine-tuning overfits (learning curve of the full fine-tuning run)
//               2 freezing BERT works as well (validation MSE with 12, 4, 1 or 0 trained encoder layers)
//               3 final pipeline (one applicant: 4 answers -> frozen encoder -> mean pooling -> one ridge regression
//                 per trait -> 4 scores) and the three frozen encoders (transfer learning)
//   column 3  results on the test set (Pearson r with 95 % CI per trait and for the mean, observer ratings and
//             self-reports; test MSE next to Zhang et al.),
//             conclusions and a QR code to the references
// Thick black arrows give the reading order: data -> 1 -> 2 -> 3 -> results.
//
// Inputs (all in this folder): poster_numbers.json (written by extract_numbers.py), aptos_widths.json (glyph widths of
// the Aptos font, used to size labels), uva_logo.png. Output: ../Poster_final.pptx.
// usage: npm install   (once)
//        node build_poster.js [out.pptx]
// Text boxes meant to be filled in or rewritten are named "TEXT: ..." (PowerPoint: Home > Arrange > Selection Pane).
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const fa = require("react-icons/fa");
const sharp = require("sharp");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "poster_numbers.json"), "utf8"));
const AP = JSON.parse(fs.readFileSync(path.join(__dirname, "aptos_widths.json"), "utf8"));
const OUT = process.argv[2] || path.join(__dirname, "..", "Poster_final.pptx");
const LOGO = path.join(__dirname, "uva_logo.png");

// ---------------------------------------------------------------------------------------------
// Style: Aptos, UvA red BC0031 for the title and the summary; all text 1B1918 (near black)
// ---------------------------------------------------------------------------------------------
const W = 47.2448, H = 27.5590, CM = 1 / 2.54;      // 120 x 70 cm
const FONT = "Aptos";
const RED = "BC0031", INK = "1B1918", WARM = "A8A29F", PANEL = "F2F2F2", WHITE = "FFFFFF";
const HAIR = "BDBDBD", GRIDC = "DCDCDC", FROZEN = "C4C4C4";
const COL = { bert: "257DE0", mpnet: "F47230", sb: "00B894" };   // one colour per encoder, as in the results
const TRAINED = INK;        // trained encoder layers near black, frozen layers grey (blue is kept for the dots)
const TS = { title: 54, names: 36, head: 32, lead: 28, body: 24, small: 20, ref: 16 };

const X0 = 2.8 * CM, XR = 117.3 * CM;
const C1 = { x: 2.8 * CM, w: 28.2 * CM };                              // left column
const R = { x: XR - 14.0, w: 14.0 };                               // results column
const DIVS = [31.7 * CM, R.x - 0.28];                               // middle of the two gutters
const M = { x: DIVS[0] + 0.28, w: DIVS[1] - 0.28 - (DIVS[0] + 0.28) }; // middle column
// The two thick black rules frame the boxes; both are RULE_GAP away from them (the boxes run from TOP to BOTTOM).
const TOP_RULE = 5.9 * CM, BOTTOM_RULE = 66.8 * CM, RULE_GAP = 1.2 * CM;
const TOP = TOP_RULE + RULE_GAP, BOTTOM = BOTTOM_RULE - RULE_GAP, HEAD_H = 2.1 * CM, GAP = 0.45, PAD = 0.32;

function mix(hex, other, f) {
  const a = parseInt(hex, 16), b = parseInt(other, 16);
  const ch = (n, s) => (n >> s) & 255;
  return [16, 8, 0].map(s => Math.round(ch(a, s) + (ch(b, s) - ch(a, s)) * f).toString(16).padStart(2, "0")).join("").toUpperCase();
}
const tint = (hex, f) => mix(hex, "FFFFFF", f);
const r3 = v => (Math.round(v * 1000 + 1e-6) / 1000).toFixed(3);
const textW = (s, pt, bold) => { const t = AP[bold ? "Aptos Bold" : "Aptos"]; return [...s].reduce((a, c) => a + (t[c] || 560), 0) * pt / 72 / 1000; };

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER_120x70", width: W, height: H });
pres.layout = "POSTER_120x70";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "Poster: Can language models judge personality like experts?";
pres.subject = "Poster, Deep Learning in Python (UvA)";
pres.author = "Backprop Boys";
pres.company = "Backprop Boys";
let S;

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------
let nameCount = 0;
const nm = n => `${n} ${++nameCount}`;
const lines = arr => arr.map((s, i) => ({ text: s, options: i < arr.length - 1 ? { breakLine: true } : {} }));

function T(text, x, y, w, h, o = {}) {
  S.addText(text, Object.assign({ x, y, w, h, fontFace: FONT, fontSize: TS.small, color: INK, margin: 0, valign: "middle",
    isTextBox: true, objectName: nm("Label") }, o));
}
function rect(x, y, w, h, o = {}) {
  S.addShape(pres.shapes.RECTANGLE, Object.assign({ x, y, w, h, line: { type: "none" }, objectName: nm("Rect") }, o));
}
function oval(x, y, d, o = {}) {
  S.addShape(pres.shapes.OVAL, Object.assign({ x, y, w: d, h: d, objectName: nm("Dot") }, o));
}
// Polyline (optionally with rounded corners) as one custom shape.
function flow(pts, o = {}) {
  const r = o.r === undefined ? 0.3 : o.r;
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  let x0 = Math.min(...xs), y0 = Math.min(...ys), x1 = Math.max(...xs), y1 = Math.max(...ys);
  if (x1 - x0 < 0.02) x1 = x0 + 0.02;
  if (y1 - y0 < 0.02) y1 = y0 + 0.02;
  const P = pts.map(p => [p[0] - x0, p[1] - y0]);
  const out = [{ x: P[0][0], y: P[0][1] }];
  for (let i = 1; i < P.length - 1; i++) {
    const [ax, ay] = P[i - 1], [bx, by] = P[i], [cx, cy] = P[i + 1];
    const l1 = Math.hypot(bx - ax, by - ay), l2 = Math.hypot(cx - bx, cy - by);
    const rr = Math.min(r, l1 / 2, l2 / 2);
    if (rr <= 0.001) { out.push({ x: bx, y: by }); continue; }
    out.push({ x: bx - (bx - ax) / l1 * rr, y: by - (by - ay) / l1 * rr });
    out.push({ x: bx + (cx - bx) / l2 * rr, y: by + (cy - by) / l2 * rr, curve: { type: "quadratic", x1: bx, y1: by } });
  }
  out.push({ x: P[P.length - 1][0], y: P[P.length - 1][1] });
  const line = { color: o.color || INK, width: o.width || 2 };
  if (o.arrow) line.endArrowType = "triangle";
  if (o.dash) line.dashType = o.dash;
  S.addShape(pres.shapes.CUSTOM_GEOMETRY, { x: x0, y: y0, w: x1 - x0, h: y1 - y0, points: out, line, objectName: nm(o.name || "Line") });
}
const hline = (x0, x1, y, color = INK, width = 1, dash) => flow([[x0, y], [x1, y]], { r: 0, color, width, dash, name: "Rule" });
const vline = (x, y0, y1, color = INK, width = 1, dash) => flow([[x, y0], [x, y1]], { r: 0, color, width, dash, name: "Rule" });
const arrowR = (x0, x1, y, w = 2) => flow([[x0, y], [x1 - 0.03, y]], { arrow: true, width: w, r: 0, name: "Arrow" });
function area(pts, color, name) {
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys);
  const points = pts.map(p => ({ x: p[0] - x0, y: p[1] - y0 }));
  points.push({ close: true });
  S.addShape(pres.shapes.CUSTOM_GEOMETRY, { x: x0, y: y0, w: Math.max(...xs) - x0, h: Math.max(...ys) - y0, points,
    fill: { color }, line: { type: "none" }, objectName: nm(name || "Area") });
}
// A section: outlined header (32 pt bold), grey box below. Returns the inner area.
function header(title, x, y, w) {
  if (textW(title, TS.head, true) > w - 0.3) console.warn("header too wide:", title);
  S.addText(title, { shape: pres.shapes.RECTANGLE, x, y, w, h: HEAD_H, line: { color: WARM, width: 3 },
    fontFace: FONT, fontSize: TS.head, bold: true, color: INK, align: "center", valign: "middle", margin: 0, objectName: nm("Header " + title) });
}
function section(title, x, y, w, h) {
  header(title, x, y, w);
  const py = y + HEAD_H + 0.04;
  rect(x, py, w, y + h - py, { fill: { color: PANEL }, objectName: nm("Panel " + title) });
  return { x: x + PAD, y: py + 0.28, w: w - 2 * PAD, bottom: y + h - 0.25 };
}
function emptyText(name, x, y, w, h, size = TS.body) {
  if (h < 0.4) { console.warn("no room for text box", name, h.toFixed(2)); return; }
  S.addText([{ text: "", options: { fontSize: size, color: INK } }], { x, y, w, h, fontFace: FONT, fontSize: size, color: INK,
    align: "left", valign: "top", margin: 0, isTextBox: true, objectName: "TEXT: " + name });
}
const figTitle = (text, x, y, w) => T(text, x, y, w, 0.5, { fontSize: TS.body, bold: true, valign: "top" });
function keySquares(items, x, y, size = TS.small, bold = false) {
  let lx = x;
  for (const [color, label] of items) {
    rect(lx, y + 0.04, 0.28, 0.28, { fill: { color }, objectName: nm("Key") });
    T(label, lx + 0.4, y - 0.02, textW(label, size, bold) + 0.2, 0.4, { fontSize: size, bold });
    lx += 0.4 + textW(label, size, bold) + 0.55;
  }
  return lx;
}

// ---------------------------------------------------------------------------------------------
// Title and footer
// ---------------------------------------------------------------------------------------------
// Two title lines: the question (the hook) large and red, the topic below it smaller and near black. If a line is too
// wide for the space next to the logo, or the two lines do not fit above the top rule, both sizes shrink in steps of 2 pt.
const TITLE = ["CAN LANGUAGE MODELS JUDGE PERSONALITY LIKE EXPERTS?", "PREDICTING HEXACO PERSONALITY TRAITS FROM ASYNCHRONOUS JOB INTERVIEW TRANSCRIPTS"];
const TITLE_SIZES = [64, 48], TITLE_TOP = 0.3;
function titleArea() {
  const lh = 1.45, lw = lh * 548 / 116, lx = XR - lw;
  const lineH = size => size / 72 * 1.08;          // capitals only: no descenders, so the lines can sit close
  let [s1, s2] = TITLE_SIZES;
  const tooBig = () => textW(TITLE[0], s1, true) > lx - X0 - 0.5 || textW(TITLE[1], s2, true) > lx - X0 - 0.5 ||
    TITLE_TOP + lineH(s1) + lineH(s2) > TOP_RULE - 0.25;
  while (s2 > 30 && tooBig()) { s1 -= 2; s2 -= 2; }
  const h1 = lineH(s1), h2 = lineH(s2);
  T(TITLE[0], X0, TITLE_TOP, lx - X0 - 0.2, h1, { fontSize: s1, bold: true, color: RED, objectName: "Title question" });
  T(TITLE[1], X0, TITLE_TOP + h1, lx - X0 - 0.2, h2, { fontSize: s2, bold: true, color: INK, objectName: "Title" });
  console.log(`title: rule ${(TOP_RULE - TITLE_TOP - h1 - h2).toFixed(2)} in below the title`);
  if (LOGO) S.addImage({ path: LOGO, x: lx, y: TITLE_TOP + (h1 + h2) / 2 - lh / 2, w: lw, h: lh, altText: "University of Amsterdam logo", objectName: "UvA logo" });
  hline(X0, XR, TOP_RULE, INK, 4.5);
  return `${s1} / ${s2}`;
}
function footer() {
  hline(X0, XR, BOTTOM_RULE, INK, 4.5);
  const fy = BOTTOM_RULE + 0.6 * CM, o = { fontSize: TS.body, bold: true };
  T("Master Program Behavioural Data Science", X0, fy, 14, 0.55, o);
  T("Course Deep Learning in Python (Raoul Grasman, Hannes Rosenbusch)", W / 2 - 10, fy, 20, 0.55, Object.assign({ align: "center" }, o));
  T([{ text: "18" }, { text: "th", options: { superscript: true } }, { text: " of December 2026" }], XR - 10, fy, 10, 0.55, Object.assign({ align: "right" }, o));
}
// Flow lines: data -> steps -> results, thick black with arrowheads; BUS1 and BUS2 are the two gutters.
const FLOW_W = 6.5, BUS1 = DIVS[0], BUS2 = DIVS[1];
const fl = (pts, arrow = true) => flow(pts, { width: FLOW_W, arrow, r: 0.3, name: "Flow" });
const tip = x => x - 0.03;   // arrowhead ends just at the box edge
let DATA_OUT = null;     // where the data arrow leaves the dataset figure (set by datasetFigure)

// ---------------------------------------------------------------------------------------------
// Column 1: summary, background, dataset
// ---------------------------------------------------------------------------------------------
const SUMMARY = "We predicted four HEXACO traits from the interview transcripts of 646 job applicants. A frozen encoder pretrained " +
  "on personality items predicted observer ratings best, with a lower error than the published Personality BERT. " +
  "Self-reports were harder to predict.";
const BACKGROUND = [
  [["In asynchronous video interviews (AVIs),", true], [" candidates record answers to predefined questions remotely. AVIs are popular in recruitment because they are standardized and scalable (Suen et al., 2019).", false]],
  [["Employers often use ", false], ["AVIs to assess personality", true], [", a key predictor of job and culture fit (Hickman et al., 2022).", false]],
  [["The ", false], ["HEXACO model", true], [" (Ashton & Lee, 2007) is a widely used model in work settings. It includes six dimensions: Honesty-Humility, Emotionality, Extraversion, Agreeableness, Conscientiousness and Openness.", false]],
  [["In a recent study, Zhang et al. (2026) trained several ", false], ["neural network models to predict HEXACO personality", true], [" scores from AVI answers.", false]],
  [["Text-only models", true], [", trained on transcripts of the spoken answers, already performed about as well as models that also used audio or video (Zhang et al., 2026).", false]],
];
// Bulleted paragraphs, 24 pt, as in the background box: each paragraph is a list of [text, bold] pieces.
const PARA_AFTER = 15, CONC_PARA_AFTER = PARA_AFTER;   // space after a bullet (pt): background, conclusions (the same)
function bulletRuns(paras, paraAfter = PARA_AFTER) {
  const runs = [];
  paras.forEach((para, i) => para.forEach(([t, bold], j) => {
    const o = { bold, fontSize: TS.body };
    if (j === 0) Object.assign(o, { bullet: { indent: 22 }, paraSpaceAfter: paraAfter });
    if (j === para.length - 1 && i < paras.length - 1) o.breakLine = true;
    runs.push({ text: t, options: o });
  }));
  return runs;
}
// Lines a 24 pt paragraph takes in a given width (8 % slack for word breaks).
const paraLines = (pieces, width) => Math.ceil(pieces.reduce((a, [t, b]) => a + textW(t, TS.body, b === true), 0) * 1.08 / width);
const LINE24 = 24 / 72 * 1.2;      // line height of 24 pt text in inches

// "Why it matters" block under the background bullets: one red-outlined box; inside it on the left a small red circle
// with a white light bulb, to its right two paragraphs (why, and for whom).
// Pieces are [text, style]: true = bold, "u" = underlined, false = plain.
const WHY = [
  [["Why it matters", "u"], [": Automatically predicting personality from AVIs could make candidate screening ", false],
   ["faster, cheaper and more standardized", true], [".", false]],
  [["For whom it matters", "u"], [": ", false], ["recruiters", true], [" (efficient screening); ", false],
   ["applicants", true], [" (consistent assessment); ", false],
   ["researchers", true], [" (understanding what text reveals about personality).", false]],
];
// The same design is used for the outlook box under the conclusions (iconBox below).
const WHY_DOT = 0.72, WHY_MARGIN = 0.14, WHY_INDENT = 0.22;   // circle diameter; inner margin; circle to text (inches)
const iconBoxTextW = w => w - 2 * WHY_MARGIN - WHY_DOT - WHY_INDENT;
const iconBoxH = (paras, w) => paras.reduce((a, p) => a + paraLines(p, iconBoxTextW(w)) * LINE24, 0) +
  0.12 * (paras.length - 1) + 2 * WHY_MARGIN + 0.1;
// A red-outlined box of width w: a small red circle with a white icon on the left, the paragraphs to its right.
async function iconBox(paras, iconName, x, y, w, name) {
  const h = iconBoxH(paras, w), tx = x + WHY_MARGIN + WHY_DOT + WHY_INDENT;
  rect(x, y, w, h, { line: { color: RED, width: 2.25 }, objectName: name + " box" });
  const dx = x + WHY_MARGIN, dy = y + h / 2 - WHY_DOT / 2, isz = WHY_DOT * 0.55;
  oval(dx, dy, WHY_DOT, { fill: { color: RED }, line: { color: RED, width: 1 }, objectName: name + " icon circle" });
  await icon(iconName, WHITE, dx + (WHY_DOT - isz) / 2, dy + (WHY_DOT - isz) / 2, isz);
  const runs = [];
  paras.forEach((para, i) => para.forEach(([t, style], j) => {
    const o = { bold: style === true };
    if (style === "u") o.underline = { style: "sng" };
    if (j === 0 && i < paras.length - 1) o.paraSpaceAfter = 9;     // paragraph settings go on the first piece
    if (j === para.length - 1 && i < paras.length - 1) o.breakLine = true;
    runs.push({ text: t, options: o });
  }));
  // the text sits in its own box, indented past the icon
  S.addText(runs, { x: tx, y: y + WHY_MARGIN, w: iconBoxTextW(w), h: h - 2 * WHY_MARGIN, fontFace: FONT, fontSize: TS.body, color: INK,
    align: "left", valign: "middle", margin: 0, isTextBox: true, objectName: "TEXT: " + name });
  return h;
}
const whyBox = b => ({ x: b.x - 0.08, w: b.w + 0.16 });
const whyH = b => iconBoxH(WHY, whyBox(b).w);
const whyBlock = (b, y) => iconBox(WHY, "FaLightbulb", whyBox(b).x, y, whyBox(b).w, "Why it matters");

// Heights in inches; the dataset box takes what is left of the column.
// textH: the five bullets (16 lines of 24 pt); whyGap: bullets to the why box; whyBelow: why box to the panel's bottom
const COL1 = { summaryH: 2.6, textH: 6.35, whyGap: 0.4, whyBelow: 0.5 };

async function column1() {
  const x = C1.x, w = C1.w;
  S.addText([{ text: "SHORT SUMMARY", options: { fontSize: TS.head, bold: true, breakLine: true } }, { text: SUMMARY, options: { fontSize: TS.lead } }],
    { shape: pres.shapes.RECTANGLE, x, y: TOP, w, h: COL1.summaryH, fill: { color: RED }, line: { color: RED, width: 3 },
      fontFace: FONT, color: WHITE, align: "center", valign: "middle", margin: 10, objectName: "TEXT: Short summary" });
  let y = TOP + COL1.summaryH + GAP;
  const background = async () => {
    const inner = { x: x + PAD, w: w - 2 * PAD };            // the inner area section() will return
    const bgH = HEAD_H + 0.04 + 0.28 + COL1.textH + COL1.whyGap + whyH(inner) + COL1.whyBelow;
    const b = section("THEORETICAL AND PRACTICAL BACKGROUND", x, y, w, bgH);
    S.addText(bulletRuns(BACKGROUND), { x: b.x, y: b.y, w: b.w, h: COL1.textH, fontFace: FONT, fontSize: TS.body, color: INK, valign: "top", margin: 0,
      objectName: "TEXT: Background" });
    await whyBlock(b, b.y + COL1.textH + COL1.whyGap);
    y += bgH + GAP;
  };
  await background();
  const d = section("THE DATASET", x, y, w, BOTTOM - y);
  console.log("dataset box height", (BOTTOM - y).toFixed(2));
  await datasetFigure(d);
}

// Font Awesome icons (react-icons), rendered to PNG once per colour.
const iconCache = {};
const ICON_ALT = { FaUserTie: "Applicant", FaVideo: "Video camera", FaFileAlt: "Transcript", FaSnowflake: "Frozen", FaLightbulb: "Light bulb" };
async function icon(name, color, x, y, size) {
  const key = name + color;
  if (!iconCache[key]) {
    const svg = renderToStaticMarkup(React.createElement(fa[name], { color: "#" + color, size: "512" }));
    iconCache[key] = "image/png;base64," + (await sharp(Buffer.from(svg)).resize(512, 512, { fit: "contain", background: { r: 0, g: 0, b: 0, alpha: 0 } }).png().toBuffer()).toString("base64");
  }
  S.addImage({ data: iconCache[key], x, y, w: size, h: size, altText: ICON_ALT[name] || "Icon", objectName: nm("Icon " + name) });
}

// Video interview (applicant in a video call) -> Whisper -> transcript -> X | y, then the split and the four traits.
// The free height of the box goes into the gaps between the three rows.
// Split bars: name (bold) above, (n = ...) below, all in one size: the largest at which the narrow Val bar still fits.
// Val: a darker warm grey than WARM, so its white text reaches a contrast of about 3.6 : 1 (enough for 20 pt bold).
const SPLITS = [[452, "Train", "5C5C5C", WHITE], [64, "Val", "8A8481", WHITE], [130, "Test", INK, WHITE]];
function splitFontSize(width) {
  const valW = width * 64 / 646 - 0.1;
  for (const size of [TS.body, 22, TS.small, 18]) if (textW("(n = 64)", size, false) <= valW && textW("Val", size, true) <= valW) return size;
  return 16;
}
async function datasetFigure(d) {
  const dia = 1.85, rad = dia / 2, k = dia / 1.85, bh = 1.75, isz = 0.98;        // k scales the video-call badge
  const fs = splitFontSize(d.w), sh = 2 * fs / 72 * 1.12 + 0.14;                  // split bars hold two lines
  const blocks = { icons: dia + 1.05, split: sh + 0.45, traits: 2 * 0.46 };      // heights of the three blocks
  const free = (d.bottom - d.y) - blocks.icons - blocks.split - blocks.traits, g = Math.max(0.15, free / 2.6);
  const cy = d.y + rad + 0.05 + g * 0.3;
  const c1 = d.x + 1.55, c2 = d.x + 5.25, bx = d.x + 7.05, bw = d.x + d.w - 0.05 - bx, xc = bx + bw / 2;
  DATA_OUT = [bx + bw, cy];
  for (const [cx, ic] of [[c1, "FaUserTie"], [c2, "FaFileAlt"]]) {
    oval(cx - rad, cy - rad, dia, { fill: { color: WHITE }, line: { color: INK, width: 2.25 }, objectName: nm("Icon circle") });
    await icon(ic, INK, cx - isz / 2, cy - isz / 2 - 0.02, isz);
  }
  const vb = 0.66 * k;                                                           // video-call badge, scaled with the circle
  oval(c1 + 0.38 * k, cy + 0.27 * k, vb, { fill: { color: INK }, line: { color: WHITE, width: 1.5 }, objectName: "Video call badge" });
  await icon("FaVideo", WHITE, c1 + 0.38 * k + (vb - 0.35 * k) / 2, cy + 0.27 * k + (vb - 0.35 * k) / 2, 0.35 * k);
  arrowR(c1 + rad + 0.06, c2 - rad - 0.06, cy, 2.75);
  T("Whisper", c1 + rad, cy - 0.52, c2 - c1 - dia, 0.4, { align: "center" });
  arrowR(c2 + rad + 0.06, bx, cy, 2.75);
  rect(bx, cy - bh / 2, bw, bh, { fill: { color: WHITE }, line: { color: INK, width: 2.25 }, objectName: "Box X y" });
  vline(xc, cy - 0.58, cy + 0.58, INK, 1);
  T("X", bx, cy - 0.74, bw / 2, 0.72, { fontSize: TS.names, bold: true, align: "center" });
  T("answers", bx, cy + 0.1, bw / 2, 0.42, { align: "center" });
  T("y", xc, cy - 0.78, bw / 2, 0.72, { fontSize: TS.names, bold: true, align: "center" });
  T("ratings", xc, cy + 0.1, bw / 2, 0.42, { align: "center" });
  const ly = cy + rad + 0.1;
  for (const [x0, title, sub] of [[c1, "Video interview", "4 questions, one per trait"], [c2, "Transcripts", "one per answer"], [xc, "Data", "observer and self"]]) {
    if (textW(sub, TS.small, false) > 3.6 || textW(title, TS.body, true) > 3.6) console.warn("dataset label too wide:", sub);
    T(title, x0 - 1.8, ly, 3.6, 0.44, { fontSize: TS.body, bold: true, align: "center" });
    T(sub, x0 - 1.8, ly + 0.46, 3.6, 0.4, { align: "center" });
  }
  const sy = ly + 0.95 + g, total = 646;
  let sx = d.x;
  for (const [n, label, fill, color] of SPLITS) {
    const w = d.w * n / total;
    S.addText([{ text: label, options: { bold: true, breakLine: true } }, { text: `(n = ${n})` }],
      { shape: pres.shapes.RECTANGLE, x: sx, y: sy, w, h: sh, fill: { color: fill }, line: { color: WHITE, width: 1.5 },
        fontFace: FONT, fontSize: fs, color, align: "center", valign: "middle", margin: 0, objectName: nm("Split " + label) });
    sx += w;
  }
  T("N = 646 applicants, official split (Zhang et al., 2026)", d.x, sy + sh + 0.04, d.w, 0.4, {});
  const ky = sy + sh + 0.45 + g;
  [["H", "Honesty-Humility"], ["X", "Extraversion"], ["A", "Agreeableness"], ["C", "Conscientiousness"]].forEach(([k, n], i) =>
    T([{ text: k, options: { bold: true } }, { text: "  " + n }], d.x + (i % 2) * 5.4, ky + Math.floor(i / 2) * 0.46, 5.4, 0.44, { fontSize: TS.body }));
  const end = ky + 0.92;
  console.log(`dataset: split labels ${fs} pt, gap between rows ${g.toFixed(2)} in`);
  if (end > d.bottom + 0.02) console.warn("dataset figure overflows by", (end - d.bottom).toFixed(2));
}

// ---------------------------------------------------------------------------------------------
// References (APA 7): not printed on the poster; a QR code leads to them
// ---------------------------------------------------------------------------------------------
const REFS = [
  [["Ashton, M. C., & Lee, K. (2007). Empirical, theoretical, and practical advantages of the HEXACO model of personality structure. "], ["Personality and Social Psychology Review, 11", 1], ["(2), 150–166. https://doi.org/10.1177/1088868306294907"]],
  [["Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In "], ["Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies", 1], [" (pp. 4171–4186). Association for Computational Linguistics. https://doi.org/10.18653/v1/N19-1423"]],
  [["Hickman, L., Bosch, N., Ng, V., Saef, R., Tay, L., & Woo, S. E. (2022). Automated video interview personality assessments: Reliability, validity, and generalizability investigations. "], ["Journal of Applied Psychology, 107", 1], ["(8), 1323–1351. https://doi.org/10.1037/apl0000695"]],
  [["Hommel, B. E., & Arslan, R. C. (2025). Language models accurately infer correlations between psychological items and scales from text alone. "], ["Advances in Methods and Practices in Psychological Science, 8", 1], ["(4), 1–19. https://doi.org/10.1177/25152459251377093"]],
  [["Jain, D., Kumar, A., & Beniwal, R. (2022). Personality BERT: A transformer-based model for personality detection from textual data. In A. K. Bashir, G. Fortino, A. Khanna, & D. Gupta (Eds.), "], ["Proceedings of International Conference on Computing and Communication Networks: ICCCN 2021", 1], [" (Lecture Notes in Networks and Systems, Vol. 394, pp. 515–522). Springer. https://doi.org/10.1007/978-981-19-0604-6_48"]],
  [["Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In K. Inui, J. Jiang, V. Ng, & X. Wan (Eds.), "], ["Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)", 1], [" (pp. 3982–3992). Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410"]],
  [["Suen, H.-Y., Chen, M. Y.-C., & Lu, S.-H. (2019). Does the use of synchrony and artificial intelligence in video interviews affect interview ratings and applicant attitudes? "], ["Computers in Human Behavior, 98", 1], [", 93–101. https://doi.org/10.1016/j.chb.2019.04.012"]],
  [["Zhang, T., Shang, J., Koutsoumpis, A., Zong, Y., de Vries, R. E., & Zheng, W. (2026). "], ["AVI-Personality: A trait-activated multimodal dataset for personality and competency assessment in asynchronous video interviews", 1], [". arXiv. https://doi.org/10.48550/arXiv.2608.25316"]],
];
// The QR code (figures/references_qr.png) opens poster/references.md on GitHub; the list is also in the speaker notes.
const REFS_TEXT = REFS.map(r => r.map(([t]) => t).join("")).join("\n");
const QR_FILE = path.join(__dirname, "..", "..", "figures", "references_qr.png");   // includes its white margin
function qrCode(x, y, size) {
  S.addImage({ path: QR_FILE, x, y, w: size, h: size, altText: "QR code to the reference list", objectName: "QR code references" });
}

// Results column: test Pearson r per trait with 95 % CI, observer ratings next to self-reports, and the test MSE next to
// Zhang et al.; below it the conclusions and a small REFERENCES box with the QR code.
// RES_EXTRA: change in height of the r charts (negative if the conclusions and the outlook box below need the room).
const RES_EXTRA = 0, RES_BOTTOM = TOP + 13.33 + RES_EXTRA;
async function resultsColumn() {
  header("RESULTS ON THE TEST SET (n = 130)", R.x, TOP, R.w);
  const top = TOP + HEAD_H + 0.04;
  rect(R.x, top, R.w, RES_BOTTOM - top, { fill: { color: PANEL }, objectName: "Panel results" });
  keySquares(MODELS.map(([, name, color]) => [color, name]), R.x + 0.4, top + 0.3, TS.small, true);
  const labW = 2.75, CHGAP = 0.55, chX1 = R.x + labW + 0.15, chW = (R.w - labW - 0.15 - CHGAP - 0.15) / 2, chX2 = chX1 + chW + CHGAP;
  const chTop = top + 1.65, chH = 7.6 + RES_EXTRA;
  const vx = (x, v) => x + chW * (LX + LW * (v - RMIN) / (RMAX - RMIN));
  for (const [x, label] of [[chX1, "Observer ratings"], [chX2, "Self-reports"]]) T(label, vx(x, 0), top + 0.75, chW * 0.8, 0.6, { fontSize: TS.body, bold: true });
  const rH = chH / 5;
  rect(R.x + 0.12, chTop + 4 * rH + 0.05, R.w - 0.24, rH - 0.1, { fill: { color: "E3E3E3" }, objectName: "Mean band" });
  TRAITS.forEach(([k, name], i) => {
    const yc = chTop + rH * (i + 0.5);
    T(k, R.x + 0.3, yc - 0.55, labW, 0.7, { fontSize: k === "Mean" ? TS.lead : TS.names, bold: true });
    T(name, R.x + 0.3, yc + 0.12, labW, 0.4, {});
  });
  for (const [x, target] of [[chX1, "observer"], [chX2, "self"]]) {
    for (const v of [0.2, 0.4, 0.6, 0.8]) vline(vx(x, v), chTop + 0.05, chTop + chH - 0.05, "D2D2D2", 1);
    S.addChart(pres.charts.BAR, rSeries(target), {
      x, y: chTop, w: chW, h: chH, barDir: "bar", barGrouping: "clustered", barGapWidthPct: BAR_GAP_PCT,
      catAxisOrientation: "maxMin", catAxisHidden: true, valAxisHidden: true,
      valAxisMinVal: RMIN, valAxisMaxVal: RMAX, valAxisMajorUnit: 0.2,
      valGridLine: { style: "none" }, catGridLine: { style: "none" },
      chartColors: MODELS.map(m => m[2]), showLegend: false,
      showValue: false,     // the values are drawn as text boxes below, to the right of the confidence intervals
      layout: { x: LX, y: 0, w: LW, h: 1 },
      chartArea: { fill: { color: WHITE, transparency: 100 } }, plotArea: { fill: { color: WHITE, transparency: 100 } },
      objectName: "Chart r " + target,
    });
    vline(vx(x, 0), chTop + 0.05, chTop + chH - 0.05, INK, 2);
    // Confidence intervals and values. The plot area fills the chart (layout above), so each category is rH high and
    // holds the 3 bars (thickness bt) plus a gap of BAR_GAP_PCT % of one bar, half above and half below the bars.
    const bt = rH / (MODELS.length + BAR_GAP_PCT / 100);
    MODELS.forEach(([key], m) => {
      const values = rValues(D.results[`${key}_${target}`]);
      values.forEach((r, c) => {
        const cy = chTop + c * rH + bt * BAR_GAP_PCT / 200 + (m + 0.5) * bt;
        // the four traits (c = 0..3): Fisher z from r and n; the mean (c = 4): bootstrap CI (see rInterval below)
        const res = D.results[`${key}_${target}`];
        const [lo, hi] = c < 4 ? rInterval(res[`test_r_${["H", "X", "A", "C"][c]}`]) : res.test_r_ci.mean;
        hline(vx(x, lo), vx(x, hi), cy, INK, 1.5);
        for (const v of [lo, hi]) vline(vx(x, v), cy - 0.09, cy + 0.09, INK, 1.5);
        const right = Math.max(r, 0, hi);             // where the value label starts
        T(fmtR(r), vx(x, right) + 0.07, cy - 0.17, 0.6, 0.34, {});
      });
    });
    for (const v of [0, 0.2, 0.4, 0.6, 0.8]) T(v === 0 ? "0" : v.toFixed(1), vx(x, v) - 0.4, chTop + chH + 0.04, 0.8, 0.34, { align: "center" });
  }
  vline(chX1 + chW + CHGAP / 2, top + 0.8, chTop + chH + 0.35, HAIR, 1.25);
  // axis title, and below it (smaller) how the CI of the mean was made
  T("Pearson r between predicted and actual test scores, with 95% CI", chX1 - 0.6, chTop + chH + 0.38, chW * 2 + CHGAP + 0.75, 0.36, { align: "center" });
  T(MEAN_CI_NOTE, chX1 - 0.6, chTop + chH + 0.74, chW * 2 + CHGAP + 0.75, 0.3,
    { align: "center", fontSize: TS.ref });
  const nlY = RES_BOTTOM - 0.72, nx0 = R.x + 2.2, nx1 = R.x + R.w - 0.75, vmin = 0.15, vmax = 0.24;
  const NX = v => nx0 + (v - vmin) / (vmax - vmin) * (nx1 - nx0);
  T("Test MSE, observer ratings: our three models and Zhang et al. (lower is better)", R.x + 0.3, nlY - 1.14, R.w - 0.6, 0.42, { bold: true });
  hline(nx0, nx1, nlY, INK, 1.5);
  T("MSE", R.x + 0.3, nlY - 0.21, 1.4, 0.42, {});
  for (const [key, , color] of MODELS) {
    const v = D.results[`${key}_observer`].test_mean;
    oval(NX(v) - 0.17, nlY - 0.17, 0.34, { fill: { color }, line: { color: WHITE, width: 1.5 } });
    T(r3(v), NX(v) - 0.6, nlY - 0.64, 1.2, 0.4, { bold: true, align: "center" });
  }
  const zhang = ZHANG_MSE, base = D.results.bert_base_mean_observer.test_baseline_mean;
  S.addShape(pres.shapes.DIAMOND, { x: NX(zhang) - 0.16, y: nlY - 0.16, w: 0.32, h: 0.32, fill: { color: INK }, line: { color: WHITE, width: 1 }, objectName: "Zhang marker" });
  T(`Zhang et al. ${r3(zhang)}`, NX(zhang) - 1.5, nlY + 0.2, 3.0, 0.4, { align: "center" });
  vline(NX(base), nlY - 0.22, nlY + 0.22, INK, 3);
  T(`mean baseline ${r3(base)}`, NX(base) - 1.75, nlY + 0.2, 3.5, 0.4, { align: "center" });
  const cy = RES_BOTTOM + GAP, QS = 3.2;          // QS: side of the QR code with its white margin
  const rw = 3.9, cw = R.w - rw - GAP;            // rw: width of the references box
  const c = section("CONCLUSIONS", R.x, cy, cw, BOTTOM - cy);
  // the four bullets at the top, the outlook box (same design as "Why it matters") at the bottom of the panel
  const conclusions = conclusionParas();
  const oBox = { x: c.x - 0.08, w: c.w + 0.16 };
  // gaps as around the why box: 0.4 in above the outlook box, 0.5 in from its bottom to the panel's bottom (c.bottom + 0.25)
  const oH = iconBoxH(OUTLOOK, oBox.w), oY = c.bottom + 0.25 - COL1.whyBelow - oH;
  const cLines = conclusions.reduce((a, p) => a + paraLines(p, c.w - 0.3), 0);
  const cNeed = cLines * 0.36 + (conclusions.length - 1) * CONC_PARA_AFTER / 72;   // 0.36 in: 24 pt line spacing measured in PowerPoint
  console.log(`conclusions: about ${cLines} lines, ${cNeed.toFixed(2)} in; space above the outlook box ${(oY - c.y - cNeed).toFixed(2)} in`);
  if (c.y + cNeed > oY - COL1.whyGap) console.warn("conclusions may run into the outlook box");
  S.addText(bulletRuns(conclusions, CONC_PARA_AFTER), { x: c.x, y: c.y, w: c.w, h: oY - COL1.whyGap - c.y, fontFace: FONT, fontSize: TS.body, color: INK,
    valign: "top", margin: 0, objectName: "TEXT: Conclusions" });
  await iconBox(OUTLOOK, "FaBinoculars", oBox.x, oY, oBox.w, "Outlook");
  // References: label and QR code centred as one group in the grey panel below the header
  const r = section("REFERENCES", R.x + cw + GAP, cy, rw, BOTTOM - cy);
  const panelTop = cy + HEAD_H + 0.04, labelH = 0.8, labelGap = 0.3;
  const groupY = (panelTop + BOTTOM) / 2 - (labelH + labelGap + QS) / 2;
  const qx = r.x + (r.w - QS) / 2, qy = groupY + labelH + labelGap;
  T(lines(["Scan for the", "full list"]), r.x, groupY, r.w, labelH, { fontSize: TS.body, align: "center", valign: "bottom" });
  qrCode(qx, qy, QS);
}
// Test MSE of Personality BERT reported by Zhang et al. (2026), Table 5 (observer ratings, mean of H, X, A, C).
const ZHANG_MSE = 0.187;
// Conclusions: the lead-in up to the colon in bold. The unexplained share comes from poster_numbers.json
// (1 - mean test R² of SurveyBot3000 on the observer ratings).
function conclusionParas() {
  const sb = D.results.surveybot_full_observer;
  const unexplained = Math.round((1 - sb.test_r2_mean) * 100);
  const bertMSE = r3(D.results.bert_base_mean_observer.test_mean);     // frozen BERT-base, test MSE
  const r2 = sb.test_r2_mean.toFixed(2).replace(/^0/, "");              // APA style: no leading zero
  return [
    [["Similar error to Zhang et al.:", true], [` On the same data, our frozen BERT-base reached a test MSE of ${bertMSE}, close to the ${r3(ZHANG_MSE)} that Zhang et al. (2026) reported for Personality BERT.`, false]],
    [["Transfer learning from personality items pays off:", true], [" SurveyBot3000, pretrained on such items, predicted both observer ratings and self-reports best on average.", false]],
    [["Observer ratings are easier to predict than self-reports:", true], [" As expected: observers rated the same answers the model reads, while self-reports came from a separate survey.", false]],
    [["Not yet like experts, not ready for hiring:", true], [` On average, ${unexplained}% of the variance in observer ratings remains unexplained, even for the best model (mean test R² = ${r2}).`, false]],
  ];
}
const OUTLOOK = [
  [["Outlook", "u"], [": Fine-tune the survey-trained encoder, add audio and video, use larger and more diverse samples, inspect fairness and links to job performance.", false]],
];

// ---------------------------------------------------------------------------------------------
// Figures for the middle
// ---------------------------------------------------------------------------------------------
// Learning curve of the fine-tuned replication (mean over seeds and traits), the overfitting gap shaded.
const VAL_BASE = D.results.bert_base_mean_observer.val_baseline_mean;
function curvePlot(x, y, w, h, c) {
  const px = x + 0.62, pw = w - 0.62 - 1.55, py = y + 0.15, ph = h - 0.95, ymax = 0.25;
  const X = e => px + (e - 1) / 19 * pw, Y = v => py + ph * (1 - v / ymax);
  for (const g of [0.1, 0.2]) hline(px, px + pw, Y(g), GRIDC, 0.75);
  const emin = c.val.indexOf(Math.min(...c.val)) + 1, vmin = c.val[emin - 1];
  const after = (arr) => arr.slice(emin - 1).map((v, i) => [X(i + emin), Y(v)]);
  area(after(c.train).concat(after(c.val).reverse()), tint(COL.bert, 0.82), "Overfitting gap (after the best epoch)");
  hline(px, px + pw, Y(VAL_BASE), INK, 1.75, "dash");
  flow(c.train.map((v, i) => [X(i + 1), Y(v)]), { width: 2.75, r: 0, color: INK, name: "Training curve" });
  flow(c.val.map((v, i) => [X(i + 1), Y(v)]), { width: 4, r: 0, color: COL.bert, name: "Validation curve" });
  hline(px, px + pw, py + ph, INK, 1.25);
  vline(px, py, py + ph, INK, 1.25);
  for (const g of [0, 0.1, 0.2]) T(g === 0 ? "0" : g.toFixed(1), x, Y(g) - 0.18, 0.5, 0.36, { align: "right" });
  for (const e of [1, 5, 10, 15, 20]) T(String(e), X(e) - 0.3, py + ph + 0.05, 0.6, 0.36, { align: "center" });
  T("epoch", px, py + ph + 0.45, pw, 0.36, { align: "center" });
  // a sentence, so 24 pt like the running text (labels inside figures stay at 20 pt)
  T(`MSE, observer ratings (mean of H, X, A, C and ${c.seeds} seeds)`, x, py - 0.65, w, 0.42, { fontSize: TS.body });
  const ex = X(20) + 0.12;
  T(lines(["mean", "baseline"]), ex, Y(VAL_BASE) - 0.68, 1.5, 0.66, { valign: "bottom" });
  T("validation", ex, Y(c.val[19]) - 0.05, 1.5, 0.36, {});
  T("training", ex, Y(c.train[19]) - 0.2, 1.5, 0.36, {});
  T("overfitting", X(11), Y(0.115) - 0.18, 2.0, 0.36, {});
  vline(X(emin), Y(vmin) + 0.12, py + ph, INK, 1.25, "sysDot");
  oval(X(emin) - 0.13, Y(vmin) - 0.13, 0.26, { fill: { color: COL.bert }, line: { color: WHITE, width: 1 }, objectName: "Best epoch" });
  T(`best epoch: ${emin}`, X(emin) + 0.1, py + ph - 0.42, 2.0, 0.36, {});
}

// Rows: 12 layer cells, a label, the validation MSE, and the dots on a shared MSE axis
// (filled = mean over seeds, open = single seeds). Rows with `group` start a labelled group.
const MEAN_D = 0.25, SEED_D = 0.17;   // dot diameters
const STRIP = { header: 0.42, group: 0.4, axis: 0.85 };
const stripH = (rows, rh) => STRIP.header + rows.filter(r => r.group).length * STRIP.group + rows.length * rh + STRIP.axis;
function stripChart(x, y, w, rows, o = {}) {
  const rh = o.rowH, sw = 1.45, cg = 0.03, cw = (sw - 11 * cg) / 12;
  const labX = x + sw + 0.2, labW = o.labW || 2.15, valX = labX + labW + 0.05, valW = 0.75;
  const ax0 = valX + valW + 0.25, ax1 = x + w - 0.15, vmin = 0.14, vmax = 0.24;
  const VX = v => ax0 + (v - vmin) / (vmax - vmin) * (ax1 - ax0);
  T("encoder layers", x, y, sw + 1.2, 0.4, { bold: true });
  T("MSE", valX, y, valW, 0.4, { bold: true });
  if (o.key) {
    // layer colours, then the dots: filled = mean over seeds, open = one seed; right-aligned as one line
    const layerKey = [[TRAINED, "trained layer"], [FROZEN, "frozen layer"]], dotKey = [[true, "mean over seeds"], [false, "single seed"]];
    const keyW = [...layerKey, ...dotKey].reduce((a, [, label]) => a + 0.4 + textW(label, TS.small) + 0.55, -0.55);
    if (keyW > x + w - 0.1 - ax0) console.warn("step 2 legend too wide");
    let kx = keySquares(layerKey, x + w - 0.1 - keyW, y, TS.small);
    for (const [filled, label] of dotKey) {
      if (filled) oval(kx, y + 0.05, MEAN_D, { fill: { color: COL.bert }, line: { color: WHITE, width: 1 }, objectName: nm("Key mean") });
      else oval(kx + 0.04, y + 0.18 - SEED_D / 2, SEED_D, { fill: { color: WHITE }, line: { color: COL.bert, width: 1.75 }, objectName: nm("Key seed") });
      T(label, kx + 0.4, y - 0.02, textW(label, TS.small) + 0.2, 0.4, {});
      kx += 0.4 + textW(label, TS.small) + 0.55;
    }
  }
  let yy = y + STRIP.header;
  const cys = rows.map((r, i) => {
    if (r.group) {
      if (i > 0) hline(x, x + w, yy + 0.03, HAIR, 1);
      if (textW(r.group, TS.small, true) > ax0 - x - 0.1) console.warn("group label too wide:", r.group);
      T(r.group, x, yy + 0.06, ax0 - x - 0.1, 0.4, { bold: true });
      yy += STRIP.group;
    }
    yy += rh;
    return yy - rh / 2;
  });
  const top = y + STRIP.header, bottom = yy;
  for (const v of [0.15, 0.2]) vline(VX(v), top, bottom, GRIDC, 0.75);
  vline(VX(VAL_BASE), top, bottom, INK, 1.75, "dash");
  const bw = textW("baseline", TS.small, false) + 0.1, bx = VX(VAL_BASE) - 0.1 - bw;
  // white fill hides the grid line behind the label (the steps sit on white cards)
  T(lines(["mean", "baseline"]), bx, bottom - 0.72, bw, 0.68, { align: "right", valign: "bottom", fill: { color: WHITE } });
  rows.forEach((r, i) => {
    const cy = cys[i];
    for (let k = 0; k < 12; k++) rect(x + k * (cw + cg), cy - 0.16, cw, 0.32, { fill: { color: k < 12 - r.trained ? FROZEN : TRAINED }, objectName: nm("Layer cell") });
    T(r.label, labX, cy - 0.2, labW, 0.4, {});
    T(r3(r.val), valX, cy - 0.2, valW, 0.4, { bold: !!r.best });
    const seeds = r.seeds || [];
    if (seeds.length > 1) seeds.forEach(v => oval(VX(v) - SEED_D / 2, cy + 0.11 - SEED_D / 2, SEED_D, { fill: { color: WHITE }, line: { color: r.dot, width: 1.75 }, objectName: nm("Seed") }));
    // with several seeds the mean sits just above them, so that it never hides a seed
    oval(VX(r.val) - MEAN_D / 2, cy - (seeds.length > 1 ? 0.1 : 0) - MEAN_D / 2, MEAN_D, { fill: { color: r.dot }, line: { color: WHITE, width: 1 } });
    if (cy > bottom - 0.75 && Math.max(r.val, ...seeds) > (0.0 + VX(0)) && VX(Math.max(r.val, ...seeds)) + 0.15 > bx) console.warn("dot under the baseline label");
  });
  hline(ax0, ax1, bottom, INK, 1.25);
  for (const v of [0.15, 0.2]) T(v.toFixed(2), VX(v) - 0.4, bottom + 0.05, 0.8, 0.36, { align: "center" });
  T("validation MSE, lower is better", ax0 - 0.6, bottom + 0.42, ax1 - ax0 + 1.2, 0.36, { align: "center" });
  return bottom + STRIP.axis;
}
const FT = D.curves;
const fineTuneRows = () => [
  { group: "Fine-tuned BERT-base", trained: 12, dot: COL.bert, label: "12 of 12 layers", val: FT.R04.val_best_mean, seeds: FT.R04.val_best_seeds },
  { trained: 4, dot: COL.bert, label: "4 of 12 layers", val: FT.R37.val_best_mean, seeds: FT.R37.val_best_seeds },
  { trained: 1, dot: COL.bert, label: "1 of 12 layers", val: FT.R06.val_best_mean, seeds: FT.R06.val_best_seeds },
  { group: "Frozen encoder", trained: 0, dot: COL.bert, label: "BERT-base", val: D.val_frozen_bert_mean },
];
const STRIP_NOTE = "Fine-tuned: [CLS] token, dense output layer, best epoch by validation (favours them). " +
  "Frozen: mean pooling, ridge regression. 4 of 12 layers: two of the three seeds ran 10 instead of 20 epochs.";

// Traits, models and the axis of the results charts (native charts: right-click > Edit Data).
// The charts show the test Pearson r between predicted and actual scores; RMIN..RMAX is the axis range.
const TRAITS = [["H", "Honesty-Humility"], ["X", "Extraversion"], ["A", "Agreeableness"], ["C", "Conscientiousness"], ["Mean", "of the 4 traits"]];
const MODELS = [["bert_base_mean", "BERT-base", COL.bert], ["mpnet_full", "all-mpnet-base-v2", COL.mpnet], ["surveybot_full", "SurveyBot3000", COL.sb]];
const RMIN = -0.3, RMAX = 0.9, LX = 0.06, LW = 0.88;
const BAR_GAP_PCT = 55;              // gap between two categories, in % of one bar's thickness (as in the chart)
const rValues = r => ["H", "X", "A", "C", "mean"].map(t => Math.round(r[`test_r_${t}`] * 100) / 100);
const rSeries = target => MODELS.map(([key, name]) => ({ name, labels: ["H", "X", "A", "C", "Mean"], values: rValues(D.results[`${key}_${target}`]) }));
// 95 % confidence interval of one Pearson r on the test set (Fisher z), from r and n alone.
// The mean of the four traits has no such formula: its four r come from the same 130 people, so they are not
// independent. Its CI is the percentile bootstrap of frozen_encoders/test_ci.py (R40; test_r_ci in poster_numbers.json):
// 10,000 resamples of the 130 test participants, the same resample for all four traits, the four r averaged in each.
const N_TEST = 130;
const MEAN_CI_NOTE = "CI of the mean: bootstrap, 10,000 resamples of the 130 test participants (all four traits resampled together)";
function rInterval(r) {
  const z = Math.atanh(r), half = 1.959964 / Math.sqrt(N_TEST - 3);
  return [Math.tanh(z - half), Math.tanh(z + half)];
}
// Correlations as in APA style: two decimals, no leading zero, a true minus sign.
const fmtR = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2).replace(/^0/, "");


// ---------------------------------------------------------------------------------------------
// Middle
// ---------------------------------------------------------------------------------------------
const SUB = 0.52;                  // a subhead line (24 pt bold) and the space below it
function claim(text, x, y, w) {
  if (textW(text, TS.body, true) > w) console.warn("subhead too wide:", text, textW(text, TS.body, true).toFixed(2), ">", w.toFixed(2));
  figTitle(text, x, y, w);
}
// Height of a wrapped note: number of lines (with 8 % slack for word breaks) times the line height (~0.017 in per pt).
const noteH = (width, note, size = TS.small) => Math.ceil(textW(note, size, false) * 1.08 / width) * size * 0.017 + 0.1;

// ---------------------------------------------------------------------------------------------
// The three steps, stacked: 1 fine-tuning overfits -> 2 freezing works as well -> 3 final pipeline -> results.
// ---------------------------------------------------------------------------------------------
// Step 3, top: one applicant -> 4 answers -> frozen encoder -> mean pooling -> one ridge regression per trait -> 4 scores.
// Every answer goes through the same frozen encoder on its own (one grey encoder per lane), and each trait has its own
// ridge regression: the answer to question H only feeds the regression for H (fixed routing, as in the replication).
const ARCH = { head: 0.8, pitch: 0.76, laneH: 0.58, gap: 0.45 };   // gap 0.45: room for the white card around step 3
const archH = () => ARCH.head + 3 * ARCH.pitch + ARCH.laneH;
function archTotal() {
  const G = ARCH.gap, fs = TS.small, wEnc = 12 * 0.15 + 11 * 0.045;
  return 1.45 + 0.8 + (textW("answer to question H", fs, false) + 0.4) + G + wEnc + G + 8 * 0.17 + G +
    (textW("ridge regression H", fs, false) + 0.4) + G + (textW("predicted H score", fs, false) + 0.1) + 0.45;
}
async function architecture(x, y, w) {
  const { pitch: P, laneH: LH, gap: G } = ARCH, fs = TS.small;
  const nL = 12, sw = 0.15, sg = 0.045, wEnc = nL * sw + (nL - 1) * sg;
  const ansW = textW("answer to question H", fs, false) + 0.4, headW = textW("ridge regression H", fs, false) + 0.4;
  const vecN = 8, vcw = 0.17, vecW = vecN * vcw, outW = textW("predicted H score", fs, false) + 0.1;
  const dia = 1.45, fan = 0.8, brk = 0.45;
  const total = dia + fan + ansW + G + wEnc + G + vecW + G + headW + G + outW + brk;
  if (Math.abs(total - archTotal()) > 0.001) console.warn("archTotal out of step");
  if (total > w + 0.005) console.warn("architecture too wide by", (total - w).toFixed(2));
  const x0 = x + Math.max(0, (w - total) / 2);
  const xa = x0 + dia + fan, xe = xa + ansW + G, xv = xe + wEnc + G, xh = xv + vecW + G, xo = xh + headW + G, xb = xo + outW + brk;
  const r0 = y + ARCH.head + LH / 2, cys = LANES.map((_, i) => r0 + i * P), mid = (cys[0] + cys[3]) / 2;
  // column heads, bottom-aligned just above the first lane
  const hy = y, hh = ARCH.head - 0.12;
  const head = (txt, cx, ww) => T(Array.isArray(txt) ? lines(txt) : txt, cx - ww / 2, hy, ww, hh, { align: "center", valign: "bottom", bold: true });
  head("4 answers", xa + ansW / 2, ansW + 0.4);
  const encHead = ["frozen encoder,", "same in every lane"];
  head(encHead, xe + wEnc / 2, wEnc + 2 * G - 0.1);
  await icon("FaSnowflake", INK, xe + wEnc / 2 - textW(encHead[0], fs, true) / 2 - 0.5, hy + hh - 0.74, 0.36);
  head("mean pooling", xv + vecW / 2, vecW + 2 * G - 0.1);
  head(["one regression", "per trait"], xh + headW / 2, headW + 0.4);
  head("4 scores", xo + outW / 2, outW + 0.3);
  // the applicant, fanning out into four answers
  oval(x0, mid - dia / 2 - 0.25, dia, { fill: { color: WHITE }, line: { color: INK, width: 2.25 }, objectName: "Applicant circle" });
  await icon("FaUserTie", INK, x0 + dia / 2 - 0.38, mid - 0.25 - 0.4, 0.76);
  T("one applicant", x0 - 0.4, mid + dia / 2 - 0.2, dia + 0.8, 0.4, { align: "center" });
  const xf = x0 + dia + fan / 2, line = pts => flow(pts, { r: 0, width: 2, name: "Pipeline line" });
  line([[x0 + dia + 0.04, mid - 0.25], [xf, mid - 0.25]]);
  line([[xf, cys[0]], [xf, cys[3]]]);
  cys.forEach(cy => arrowR(xf, xa - 0.04, cy));
  LANES.forEach((k, i) => {
    const cy = cys[i];
    S.addText([{ text: "answer to question " }, { text: k, options: { bold: true } }], { shape: pres.shapes.RECTANGLE, x: xa, y: cy - LH / 2, w: ansW, h: LH,
      fill: { color: WHITE }, line: { color: INK, width: 1.25 }, fontFace: FONT, fontSize: fs, color: INK, align: "center", valign: "middle", margin: 0, objectName: nm("Answer " + k) });
    arrowR(xa + ansW + 0.04, xe - 0.04, cy);
    for (let j = 0; j < nL; j++) rect(xe + j * (sw + sg), cy - LH / 2, sw, LH, { fill: { color: FROZEN }, objectName: nm("Frozen layer " + k) });
    arrowR(xe + wEnc + 0.04, xv - 0.04, cy);
    for (let j = 0; j < vecN; j++) rect(xv + j * vcw, cy - 0.15, vcw, 0.3, { fill: { color: WHITE }, line: { color: INK, width: 1 }, objectName: nm("Vector cell " + k) });
    arrowR(xv + vecW + 0.04, xh - 0.04, cy);
    S.addText([{ text: "ridge regression " }, { text: k, options: { bold: true } }], { shape: pres.shapes.RECTANGLE, x: xh, y: cy - LH / 2, w: headW, h: LH,
      fill: { color: WHITE }, line: { color: INK, width: 1.25 }, fontFace: FONT, fontSize: fs, color: INK, align: "center", valign: "middle", margin: 0, objectName: nm("Head " + k) });
    arrowR(xh + headW + 0.04, xo - 0.04, cy);
    T([{ text: "predicted " }, { text: k, options: { bold: true } }, { text: " score" }], xo, cy - 0.2, outW, 0.4, {});
  });
  // bracket that gathers the four scores; the flow to the results leaves from its middle
  const bx = xb - 0.15;
  line([[bx, cys[0]], [bx, cys[3]]]);
  cys.forEach(cy => line([[bx - 0.22, cy], [bx, cy]]));
  return { outX: bx, outY: mid, bottom: cys[3] + LH / 2, x0, x1: xb };
}

const BADGE = 0.56;                // diameter of the step numbers
function numBadge(n, x, cy) {      // red circle (the red of the summary box), white bold number
  S.addText(String(n), { shape: pres.shapes.OVAL, x, y: cy - BADGE / 2, w: BADGE, h: BADGE, fill: { color: RED }, line: { color: RED, width: 2.75 },
    fontFace: FONT, fontSize: TS.body, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, objectName: nm("Step number " + n) });
}
const STEPS = [[1, "Fine-tuning overfits after epoch 7"], [2, "Freezing BERT works as well"],
  [3, "Final pipeline: a frozen encoder and one ridge regression per trait"]];
const SUBHEAD = "Replicated model: Personality BERT (Jain et al., 2022), as used by Zhang et al. (2026)";
const LANES = ["H", "X", "A", "C"];
// Step 3, below: the three frozen encoders, one line each, under one line on transfer learning.
const ENC_ROWS = [
  [COL.bert, "BERT-base", "general language model, the encoder of the replication (Devlin et al., 2019)"],
  [COL.mpnet, "all-mpnet-base-v2", "sentence transformer: one vector sums up a whole text (Reimers & Gurevych, 2019)"],
  [COL.sb, "SurveyBot3000", "all-mpnet-base-v2, trained further on personality items (Hommel & Arslan, 2025)"],
];
const ENC_INTRO = [["Transfer learning: ", true], ["the frozen encoder is one of three pretrained models; only the ridge regressions learn from our data", false]];
const ER = { intro: 0.6, pitch: 0.62, chipH: 0.44 };
const encRowsH = () => ER.intro + 3 * ER.pitch;
const introW = () => ENC_INTRO.reduce((a, [t, b]) => a + textW(t, TS.body, b), 0);
const chipColW = () => Math.max(...ENC_ROWS.map(r => textW(r[1], TS.small, true))) + 0.36;
const encRowsW = () => Math.max(introW(), chipColW() + 0.3 + Math.max(...ENC_ROWS.map(r => textW(r[2], TS.body, false))));
function encoderRows(x, y) {
  T(ENC_INTRO.map(([t, b]) => ({ text: t, options: { bold: b } })), x, y, introW() + 0.3, 0.45, { fontSize: TS.body, objectName: "TEXT: Transfer learning (draft)" });
  const cc = chipColW();
  ENC_ROWS.forEach(([color, name, what], i) => {
    const ry = y + ER.intro + i * ER.pitch;
    S.addText(name, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x, y: ry + (ER.pitch - ER.chipH) / 2, w: cc, h: ER.chipH,
      fill: { color: tint(color, 0.72) }, line: { color, width: 2 }, fontFace: FONT, fontSize: TS.small, bold: true, color: INK,
      align: "center", valign: "middle", margin: 0, objectName: nm("Chip " + name) });
    T(what, x + cc + 0.3, ry, textW(what, TS.body, false) + 0.3, ER.pitch, { fontSize: TS.body, objectName: "TEXT: Encoder " + name });
  });
}

// Layout of the middle column. Each step sits on its own white card on the grey panel. The step numbers and titles
// share one left indent (the left edge of the step 3 diagram), the figures of steps 1 and 2 are centred.
// Free height first makes the learning curve taller (up to curveGrow), the rest goes into the gaps between the cards.
const MID = {
  figW: 16.2,          // width of the figures of steps 1 and 2 (was 13.2; the panel is ~18.2 in wide inside)
  curveH: 3.25,        // smallest height of the learning curve
  curveGrow: 0.6,      // the curve grows by at most this much when there is free height
  rowH: 0.5,           // row height of the step 2 chart (was 0.43)
  topPad: 0.2,         // between the subhead and the first card
  cardInset: 0.2,      // card edge to panel edge (left and right)
  cardPad: 0.22,       // card edge to its content (top and bottom)
  gapMin: 0.72, gapMax: 0.95,  // gap between two cards; it holds the arrow
  encGap: 0.45,        // between the step 3 diagram and the encoder rows
};

async function middle() {
  const s = section("REPLICATION AND OUR TWIST", M.x, TOP, M.w, BOTTOM - TOP);
  const mid = s.x + s.w / 2, figW = MID.figW, fx = mid - figW / 2, rows = fineTuneRows();
  const L = mid - archTotal() / 2;                         // the indent for numbers, titles, subhead and encoder rows
  const cardX = M.x + MID.cardInset, cardW = M.w - 2 * MID.cardInset;
  if (encRowsW() > s.x + s.w - L) console.warn("encoder rows too wide by", (encRowsW() - (s.x + s.w - L)).toFixed(2));
  if (L - cardX < 0.25 || fx - cardX < 0.25) console.warn("content too close to the card edge:", (L - cardX).toFixed(2), (fx - cardX).toFixed(2));

  // Heights of the parts, so that the free height can be shared out before anything is drawn.
  const noteHeight = noteH(figW, STRIP_NOTE, TS.body);
  const body1 = curveH => 0.5 + curveH + 0.02;                   // curve title line + curve
  const body2 = stripH(rows, MID.rowH) - 0.05 + noteHeight;      // strip chart + note
  const body3 = 0.08 + archH() + MID.encGap + encRowsH();        // pipeline + encoder rows
  const cardExtra = 2 * MID.cardPad + SUB;                       // padding and the step title line of one card
  const subheadH = SUB + 0.1;
  const fixed = subheadH + MID.topPad + 3 * cardExtra + body1(MID.curveH) + body2 + body3 + 2 * MID.gapMin;
  let free = s.bottom - s.y - fixed;
  const grow = Math.min(MID.curveGrow, Math.max(0, free * 0.5));
  free -= grow;
  const gap = Math.min(MID.gapMax, MID.gapMin + Math.max(0, free) / 3);
  const curveH = MID.curveH + grow;
  const bottomMargin = free - 2 * (gap - MID.gapMin);
  console.log(`middle: curve height ${curveH.toFixed(2)} in, gap between cards ${gap.toFixed(2)}, bottom margin ${bottomMargin.toFixed(2)}`);
  if (bottomMargin < 0) console.warn("middle overflows by", (-bottomMargin).toFixed(2));

  T(SUBHEAD, L, s.y, s.x + s.w - L, 0.5, { fontSize: TS.body, bold: true, valign: "top" });
  // A step: white card first (so it lies behind the content), then number + title.
  // Returns the card's top and bottom, where its content starts and where its number is.
  const stepCard = (n, top, bodyH) => {
    const h = cardExtra + bodyH;
    rect(cardX, top, cardW, h, { fill: { color: WHITE }, line: { color: HAIR, width: 1 }, objectName: "Card step " + n });
    const y = top + MID.cardPad;
    numBadge(n, L, y + 0.22);
    claim(STEPS[n - 1][1], L + BADGE + 0.2, y, s.x + s.w - (L + BADGE + 0.2));
    return { top, bottom: top + h, body: y + SUB, cx: L + BADGE / 2, cy: y + 0.22 };
  };
  // step 1: learning curve of the full fine-tuning run
  const h1 = stepCard(1, s.y + subheadH + MID.topPad, body1(curveH));
  curvePlot(fx, h1.body + 0.5, figW, curveH, FT.R04);
  // step 2: validation MSE with 12, 4, 1 or 0 trained encoder layers
  const h2 = stepCard(2, h1.bottom + gap, body2);
  const e = stripChart(fx, h2.body, figW, rows, { rowH: MID.rowH, labW: 2.15, key: true });
  T(STRIP_NOTE, fx, e - 0.05, figW, noteHeight, { valign: "top", fontSize: TS.body });
  // step 3: the final pipeline and the three encoders
  const h3 = stepCard(3, h2.bottom + gap, body3);
  const a = await architecture(s.x, h3.body + 0.08, s.w);
  encoderRows(L, a.bottom + MID.encGap);
  // flow: data -> 1 -> 2 -> 3 -> results; between two cards a short arrow in the gap, under the step numbers
  const [dx, dy] = DATA_OUT;
  fl([[dx, dy], [BUS1, dy], [BUS1, h1.cy], [tip(L), h1.cy]]);
  for (const [from, to] of [[h1, h2], [h2, h3]])
    fl([[from.cx, from.bottom + 0.05], [from.cx, to.top - 0.04]]);
  flow([[a.outX, a.outY], [BUS2 - 0.14, a.outY], [BUS2 - 0.14, TOP + HEAD_H / 2], [tip(R.x), TOP + HEAD_H / 2]],
    { width: FLOW_W, arrow: true, r: 0.18, name: "Flow" });
}

// ---------------------------------------------------------------------------------------------
// The slide
// ---------------------------------------------------------------------------------------------
const NOTES = "Poster, 120 x 70 cm. Read from left to right; the black arrows give the order: data -> 1 -> 2 -> 3 -> results.\n\n" +
  "QR code: opens the reference list (poster/references.md in the GitHub repository). " +
  "Draft text: text boxes named 'TEXT: ... (draft)' in the Selection Pane.\n\nReferences (APA 7):\n" + REFS_TEXT;

async function build() {
  S = pres.addSlide();
  S.background = { color: WHITE };
  S.addNotes(NOTES);
  const ts = titleArea();
  await column1();
  await resultsColumn();
  await middle();               // last, so the flow arrows lie on top of the boxes
  footer();
  console.log("title size", ts);
  // Two fixes to the XML that pptxgenjs writes: it repeats paragraph settings after a run inside a paragraph (PowerPoint
  // then shows extra line breaks), and its arrowheads are small at poster size.
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(await pres.write({ outputType: "nodebuffer" }));
  for (const f of Object.keys(zip.files).filter(f => /^ppt\/slides\/slide\d+\.xml$/.test(f))) {
    const xml = await zip.file(f).async("string");
    const fixed = xml.replace(/(<\/a:r>|<a:br\/>)<a:pPr\b[^>]*?(?:\/>|>.*?<\/a:pPr>)/gs, "$1")
      .replace(/<p:sp>[\s\S]*?<\/p:sp>/g, sp => /name="Flow \d+"/.test(sp)
        ? sp.replace('<a:tailEnd type="triangle"/>', '<a:tailEnd type="triangle" w="lg" len="med"/>') : sp);
    zip.file(f, fixed);
  }
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT);
}
build().catch(e => { console.error(e); process.exit(1); });
