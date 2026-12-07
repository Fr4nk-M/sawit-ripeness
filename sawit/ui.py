"""Tampilan aplikasi (CSS + potongan HTML): latar hutan sawit digital, kartu kaca, animasi, ikon SVG.

Dipisah dari app.py agar app.py hanya berisi alur: unggah -> validasi -> klasifikasi -> tampil.
Semua teks yang berasal dari pengguna (mis. nama berkas) harus lewat `html.escape`.
Gambar latar dilayani Streamlit dari folder `static/` (config.toml: enableStaticServing = true).
"""
from __future__ import annotations

from html import escape

# Warna per kelas (indeks 0..4 = Mentah .. Busuk). Teks pada lencana selalu gelap agar kontras.
CLASS_COLORS = ["#7DD3FC", "#FBBF24", "#34D399", "#FB923C", "#F87171"]
BAR_LOW = "#FBBF24"

_ICONS = {
    "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
            '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/><path d="M12 3v12"/>',
    "camera": '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/>'
              '<circle cx="12" cy="13" r="3"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "clipboard": '<rect x="8" y="2" width="8" height="4" rx="1"/>'
                 '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="m9 14 2 2 4-4"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
              '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "warn": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
            '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "palette": '<circle cx="13.5" cy="6.5" r=".5"/><circle cx="17.5" cy="10.5" r=".5"/><circle cx="8.5" cy="7.5" r=".5"/>'
               '<circle cx="6.5" cy="12.5" r=".5"/>'
               '<path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.926 0 1.648-.746 1.648-1.688 0-.437-.18-.835-.437-1.125-.29-.289-.438-.652-.438-1.125a1.64 1.64 0 0 1 1.668-1.668h1.996c3.051 0 5.555-2.503 5.555-5.554C21.965 6.012 17.461 2 12 2z"/>',
}


def svg(name: str, size: int = 20, cls: str = "") -> str:
    return (f'<svg class="ic {cls}" viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" '
            f'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{_ICONS[name]}</svg>')


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

:root {
  --ink: #F2FBF8; --muted: #C9DEDA; --em: #34D399; --em2: #2DD4BF; --amber: #FBBF24;
  --glass: rgba(5, 24, 36, .90); --glass2: rgba(255, 255, 255, .09); --edge: rgba(255, 255, 255, .18);
  --shadow: 0 18px 48px rgba(0, 0, 0, .38);
}

/* ---------- latar ---------- */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: #06202E; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent; }
.stApp::before {
  content: ""; position: fixed; inset: -3%; z-index: 0; pointer-events: none;
  background: url("app/static/bg.jpg") center / cover no-repeat, #06202E;
  filter: blur(3px) brightness(.8) saturate(.95);
}
.stApp::after {
  content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background: linear-gradient(180deg, rgba(4, 20, 30, .50) 0%, rgba(4, 20, 30, .32) 40%, rgba(4, 20, 30, .5) 100%);
}
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { display: none !important; }
.block-container { position: relative; z-index: 2; max-width: 1280px; padding: 0 48px 28px 48px !important; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1 { font-family: 'Poppins', Arial, sans-serif; color: var(--ink); }
.sw-card, .sw-card *, .sw-glass, .sw-glass *, .sw-header, .sw-header *, .sw-footer, .sw-hero, .sw-hero *,
.sw-eyebrow, .sw-label { font-family: 'Poppins', Arial, sans-serif; }

.sw-fireflies { position: fixed; inset: 0; z-index: 1; pointer-events: none; overflow: hidden; }
.sw-fireflies i { position: absolute; width: 4px; height: 4px; border-radius: 50%; background: #B7F7D2;
  box-shadow: 0 0 10px 3px rgba(94, 234, 180, .4); opacity: 0; animation: sw-float 14s linear infinite; }

@keyframes sw-drift { from { transform: scale(1) translate3d(0, 0, 0); } to { transform: scale(1.07) translate3d(-1.2%, -1%, 0); } }
@keyframes sw-float { 0% { transform: translate3d(0, 0, 0); opacity: 0; } 15% { opacity: .55; } 85% { opacity: .3; }
  100% { transform: translate3d(36px, -150px, 0); opacity: 0; } }
@keyframes sw-rise { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
@keyframes sw-pop { 0% { opacity: 0; transform: scale(.92); } 60% { transform: scale(1.03); } 100% { opacity: 1; transform: none; } }
@keyframes sw-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes sw-ring { from { stroke-dashoffset: 226; } }
@keyframes sw-pulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, .0); } 50% { box-shadow: 0 0 0 8px rgba(52, 211, 153, .12); } }
@keyframes sw-bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }
@keyframes sw-shine { from { background-position: 0% 50%; } to { background-position: 200% 50%; } }

/* ---------- header ---------- */
.sw-header { height: 88px; display: flex; align-items: center; justify-content: space-between; gap: 16px;
             animation: sw-rise .6s ease both; }
.sw-brand { display: flex; align-items: center; gap: 12px; color: #fff; }
.sw-logo { width: 42px; height: 42px; border-radius: 14px; background: linear-gradient(135deg, #34D399, #2DD4BF);
           color: #03221C; display: flex; align-items: center; justify-content: center; flex: none;
           box-shadow: 0 6px 20px rgba(52, 211, 153, .4); }
.sw-brand b { font-weight: 600; font-size: 16px; line-height: 1.15; color: #fff; }
.sw-by { font-size: 14px; color: #E3F4F0; text-align: right; padding: 8px 16px; border-radius: 999px;
         background: rgba(5, 24, 36, .85); border: 1px solid var(--edge); backdrop-filter: blur(8px); }

/* ---------- hero ---------- */
.sw-eyebrow { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px 6px 10px; border-radius: 999px;
              font-size: 14px; font-weight: 500; color: #CFFAE6; background: rgba(4, 28, 36, .85);
              border: 1px solid rgba(52, 211, 153, .35); animation: sw-rise .6s .05s ease both; }
.stApp h1 { font-size: clamp(30px, 3.5vw, 44px) !important; font-weight: 700 !important; line-height: 1.12 !important;
            margin: 14px 0 10px 0 !important; padding: 0 !important; animation: sw-rise .6s .1s ease both;
            background: linear-gradient(90deg, #FFFFFF 0%, #E3FBEF 60%, #FEF3C7 100%); background-size: 200% 100%;
            -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; color: transparent !important; filter: drop-shadow(0 2px 10px rgba(0, 0, 0, .55)); }
.sw-intro { margin: 0 0 18px 0; max-width: 620px; font-size: 18px; line-height: 1.65; color: #F2FBF8; text-shadow: 0 1px 12px rgba(0, 0, 0, .55);
            animation: sw-rise .6s .15s ease both; }
.sw-chips { display: flex; flex-wrap: wrap; gap: 10px; margin: 0 0 26px 0; animation: sw-rise .6s .2s ease both; }
.sw-chip { display: flex; align-items: center; gap: 10px; padding: 10px 18px 10px 10px; border-radius: 14px;
           background: rgba(5, 24, 36, .88); border: 1px solid var(--edge); backdrop-filter: blur(10px);
           transition: transform .25s ease, border-color .25s ease, background .25s ease; }
.sw-chip:hover { transform: translateY(-3px); border-color: rgba(52, 211, 153, .6); background: rgba(52, 211, 153, .1); }
.sw-chip .ci { width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
               background: rgba(52, 211, 153, .16); color: #6EE7B7; flex: none; }
.sw-chip b { display: block; font-size: 17px; font-weight: 700; color: #fff; line-height: 1.1; }
.sw-chip span { font-size: 13px; color: var(--muted); }

/* ---------- kartu unggah ---------- */
.st-key-card_upload { background: var(--glass); border: 1px solid var(--edge); border-radius: 24px; padding: 26px;
  backdrop-filter: blur(16px) saturate(1.2); box-shadow: var(--shadow); animation: sw-rise .7s .25s ease both;
  transition: border-color .3s ease, box-shadow .3s ease; }
.st-key-card_upload:hover { border-color: rgba(52, 211, 153, .45); box-shadow: var(--shadow), 0 0 0 1px rgba(52, 211, 153, .12); }
.st-key-card_upload p, .st-key-card_upload label { color: var(--ink); }
.sw-label { display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 600; margin: 0 0 12px 0; color: #fff; }
.sw-label .ic { color: #6EE7B7; }
.sw-status { font-size: 14.5px; color: var(--muted); overflow-wrap: anywhere; }

[data-testid="stFileUploaderDropzone"] {
  flex-direction: column; align-items: center; justify-content: center; gap: 8px; min-height: 210px; text-align: center;
  border: 2px dashed rgba(110, 231, 183, .55); border-radius: 18px; color: var(--muted);
  background: radial-gradient(70% 90% at 50% 0%, rgba(52, 211, 153, .16), rgba(255, 255, 255, .05));
  transition: border-color .25s ease, background .25s ease, transform .25s ease; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: #6EE7B7; transform: translateY(-2px);
  background: radial-gradient(70% 90% at 50% 0%, rgba(52, 211, 153, .26), rgba(255, 255, 255, .05)); }
[data-testid="stFileUploaderDropzoneInstructions"] { flex-direction: column; align-items: center; text-align: center; order: 0; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span { display: none; }
[data-testid="stFileUploaderDropzoneInstructions"] > div { margin: 0; }
[data-testid="stFileUploaderDropzoneInstructions"] > div::before {
  content: "Seret foto ke sini (JPG atau PNG)"; display: block; font-size: 17px; font-weight: 500; color: #fff; }
[data-testid="stFileUploaderDropzoneInstructions"] > div::after { content: "atau"; display: block; margin-top: 6px;
  font-size: 15px; color: var(--muted); text-align: center; }
[data-testid="stFileUploaderDropzoneInstructions"] svg { display: none; }
[data-testid="stFileUploaderDropzoneInstructions"]::before {
  content: ""; width: 56px; height: 56px; margin: 0 auto 6px; border-radius: 18px; animation: sw-bob 3s ease-in-out infinite;
  background: rgba(52, 211, 153, .16) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%236EE7B7' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpath d='m17 8-5-5-5 5'/%3E%3Cpath d='M12 3v12'/%3E%3C/svg%3E") center / 28px no-repeat; }
[data-testid="stFileUploaderDropzone"] > span { order: 1; margin: 0; }
[data-testid="stFileUploaderDropzone"] > span > button {
  min-height: 44px; padding: 0 24px; border-radius: 999px; border: 1.5px solid #6EE7B7; background: rgba(52, 211, 153, .12);
  transition: background .2s ease, transform .2s ease; }
[data-testid="stFileUploaderDropzone"] > span > button:hover { background: rgba(52, 211, 153, .28); transform: translateY(-1px); }
[data-testid="stFileUploaderDropzone"] > span > button > div { display: none; }
[data-testid="stFileUploaderDropzone"] > span > button::after {
  content: "Pilih foto"; font-size: 16px; font-weight: 600; color: #D7FBEA; font-family: 'Poppins', Arial, sans-serif; }
[data-testid="stFileUploaderDropzone"] [data-testid="stFileChips"], [data-testid="stFileUploaderFile"] { display: none !important; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"]) { display: none; }

[data-testid="stImage"] { animation: sw-pop .6s ease both; }
[data-testid="stImage"] img { border-radius: 16px; max-height: 320px; width: 100%; object-fit: contain; background: #04141D;
  box-shadow: 0 10px 28px rgba(0, 0, 0, .45); border: 1px solid var(--edge); }

.st-key-card_upload [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: 12px; align-items: center; }
.st-key-card_upload [data-testid="stHorizontalBlock"] > div:nth-child(1) { flex: 1 1 auto; min-width: 0; width: auto; }
.st-key-card_upload [data-testid="stHorizontalBlock"] > div:nth-child(2) { flex: 0 0 104px; width: 104px; min-width: 104px; }
.st-key-card_upload [data-testid="stHorizontalBlock"] > div:nth-child(3) { flex: 0 0 168px; width: 168px; min-width: 168px; }
.st-key-btn_classify, .st-key-btn_clear, .st-key-btn_classify [data-testid="stButton"], .st-key-btn_clear [data-testid="stButton"] { width: 100% !important; }
.st-key-btn_classify button, .st-key-btn_clear button {
  min-height: 48px; border-radius: 999px; font-weight: 600; font-size: 16px; width: 100%;
  transition: transform .2s ease, box-shadow .25s ease, background .25s ease, border-color .25s ease; }
.st-key-btn_classify button { border: 0; background: linear-gradient(135deg, #34D399, #2DD4BF); color: #03221C;
  box-shadow: 0 8px 22px rgba(45, 212, 191, .35); }
.st-key-btn_classify button:hover { transform: translateY(-2px); box-shadow: 0 12px 28px rgba(45, 212, 191, .55); color: #03221C; }
.st-key-btn_classify button:active { transform: translateY(0); }
.st-key-btn_classify button p, .st-key-btn_classify button span { color: #03221C !important; }
.st-key-btn_clear button { background: transparent; border: 1.5px solid rgba(255, 255, 255, .35); color: #fff; }
.st-key-btn_clear button:hover { border-color: #fff; background: rgba(255, 255, 255, .1); color: #fff; }
.st-key-btn_clear button p, .st-key-btn_clear button span { color: #fff !important; }
.st-key-card_upload [data-testid="stAlert"] { border-radius: 14px; background: rgba(251, 191, 36, .12);
  border: 1px solid rgba(251, 191, 36, .5); animation: sw-rise .4s ease both; }
.st-key-card_upload [data-testid="stAlert"] p { color: #FFF1C2; font-size: 15px; }
.st-key-card_upload [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
  background: rgba(248, 113, 113, .14); border-color: rgba(248, 113, 113, .65); }
.st-key-card_upload [data-testid="stAlertContentError"] p { color: #FFE1E1; font-weight: 600; }

/* ---------- kartu kanan ---------- */
.sw-card { background: var(--glass); border: 1px solid var(--edge); border-radius: 24px; padding: 26px; margin-bottom: 20px;
  backdrop-filter: blur(16px) saturate(1.2); box-shadow: var(--shadow); color: var(--ink);
  animation: sw-rise .7s .3s ease both; transition: transform .3s ease, border-color .3s ease; }
.sw-card:hover { transform: translateY(-3px); border-color: rgba(52, 211, 153, .45); }
.sw-card p, .sw-card li { color: #E3F4F0; font-size: 16px; line-height: 1.6; }
.sw-h2i { margin: 0 0 14px 0; display: flex; align-items: center; gap: 14px; }
.sw-ico { width: 44px; height: 44px; border-radius: 14px; background: linear-gradient(135deg, rgba(52, 211, 153, .3), rgba(45, 212, 191, .15));
          border: 1px solid rgba(52, 211, 153, .4); color: #6EE7B7; display: flex; align-items: center; justify-content: center; flex: none; }
.sw-h2t { font-size: 21px; font-weight: 600; color: #fff; }
.sw-steps { list-style: none; margin: 16px 0 0 0; padding: 0; display: grid; gap: 12px; }
.sw-steps li { display: flex; align-items: center; gap: 14px; padding: 13px 14px; border-radius: 16px; font-size: 16px; color: #F2FBF8;
  background: var(--glass2); border: 1px solid rgba(255, 255, 255, .09); transition: transform .25s ease, background .25s ease; }
.sw-steps li:hover { transform: translateX(4px); background: rgba(52, 211, 153, .1); }
.sw-steps .n { width: 36px; height: 36px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
  background: rgba(52, 211, 153, .18); color: #6EE7B7; flex: none; }
.sw-steps small { display: block; font-size: 12px; letter-spacing: .6px; text-transform: uppercase; color: var(--muted); }

.sw-badge { display: flex; align-items: center; gap: 14px; padding: 14px 18px; border-radius: 18px; color: #04141D;
  animation: sw-pop .6s .15s ease both; box-shadow: 0 10px 28px rgba(0, 0, 0, .3); position: relative; overflow: hidden; }
.sw-badge::after { content: ""; position: absolute; inset: 0; background: linear-gradient(110deg, transparent 30%, rgba(255, 255, 255, .45) 50%, transparent 70%);
  background-size: 250% 100%; animation: sw-shine 3.2s ease-in-out 1; mix-blend-mode: soft-light; }
.sw-badge .t { font-size: clamp(20px, 2.4vw, 26px); font-weight: 700; line-height: 1.1; letter-spacing: .3px; text-transform: uppercase; }
.sw-badge .s { font-size: 14px; font-weight: 500; margin-top: 3px; color: #04141D; }
.sw-badge .bi { flex: none; width: 46px; height: 46px; border-radius: 14px; background: rgba(255, 255, 255, .45); display: flex;
  align-items: center; justify-content: center; }
.sw-gauge { display: flex; align-items: center; gap: 18px; margin: 18px 0 6px; }
.sw-gauge .ring { position: relative; width: 88px; height: 88px; flex: none; }
.sw-gauge svg.r { width: 88px; height: 88px; transform: rotate(-90deg); }
.sw-gauge circle { fill: none; stroke-width: 9; stroke-linecap: round; }
.sw-gauge .bg { stroke: rgba(255, 255, 255, .12); }
.sw-gauge .fg { stroke-dasharray: 226; animation: sw-ring 1.2s .3s cubic-bezier(.2, .8, .2, 1) both; }
.sw-gauge .pc { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-size: 20px; font-weight: 700; color: #fff; }
.sw-gauge .tx b { display: block; font-size: 16px; font-weight: 600; color: #fff; }
.sw-gauge .tx span { font-size: 14px; color: var(--muted); }
.sw-scale { margin: 14px 0 4px; }
.sw-scale .seg { display: grid; grid-template-columns: repeat(5, 1fr); gap: 5px; }
.sw-scale .seg i { height: 8px; border-radius: 999px; opacity: .28; transform-origin: left; animation: sw-grow .6s ease both; }
.sw-scale .seg i.on { opacity: 1; box-shadow: 0 0 14px currentColor; }
.sw-scale .lbl { display: flex; justify-content: space-between; margin-top: 6px; font-size: 12.5px; color: var(--muted); }
.sw-sub { font-size: 15px; font-weight: 600; margin: 18px 0 10px; color: #fff; display: flex; align-items: center; gap: 8px; }
.sw-sub .ic { color: #6EE7B7; }
.sw-cls { display: grid; grid-template-columns: 156px minmax(0, 1fr) 46px; align-items: center; gap: 10px;
  font-size: 14px; margin-bottom: 9px; color: #E3F4F0; white-space: nowrap; }
.sw-cls .nm { display: flex; align-items: center; gap: 8px; }
.sw-cls .nm i { width: 9px; height: 9px; border-radius: 50%; flex: none; }
.sw-cls.top { font-weight: 600; color: #fff; }
.sw-cls .track { height: 10px; border-radius: 999px; background: rgba(255, 255, 255, .1); overflow: hidden; }
.sw-cls .track > i { display: block; height: 100%; border-radius: 999px; transform-origin: left; animation: sw-grow .9s cubic-bezier(.2, .8, .2, 1) both; }
.sw-cls span:last-child { text-align: right; }
.sw-note { margin-top: 14px; display: flex; gap: 10px; padding: 13px 14px; border-radius: 14px; font-size: 14px; line-height: 1.55; }
.sw-note .ic { flex: none; margin-top: 1px; }
.sw-note span { color: inherit; }
.sw-note.info { background: rgba(14, 60, 84, .85); border: 1px solid rgba(56, 189, 248, .6); color: #E3F6FF; }
.sw-note.warn { background: rgba(70, 52, 8, .85); border: 1px solid rgba(251, 191, 36, .6); color: #FFF1C2; }
.sw-glass { background: rgba(5, 24, 36, .86); border: 1px solid var(--edge); border-radius: 24px; padding: 24px 26px; color: #fff;
  backdrop-filter: blur(14px); animation: sw-rise .7s .4s ease both; transition: transform .3s ease, border-color .3s ease; }
.sw-glass:hover { transform: translateY(-3px); border-color: rgba(52, 211, 153, .45); }
.sw-glass .sw-h2t { font-size: 18px; }
.sw-glass .sw-ico { width: 38px; height: 38px; border-radius: 12px; }
.sw-kv { display: grid; gap: 14px; margin-top: 4px; }
.sw-kv > div { display: grid; grid-template-columns: 34px minmax(0, 1fr); gap: 12px; align-items: start; }
.sw-kv .ki { width: 34px; height: 34px; border-radius: 10px; background: rgba(52, 211, 153, .14); color: #6EE7B7;
  display: flex; align-items: center; justify-content: center; }
.sw-kv small { display: block; font-size: 12px; letter-spacing: .6px; text-transform: uppercase; color: var(--muted); margin-bottom: 1px; }
.sw-kv span { font-size: 15px; line-height: 1.55; color: #fff; }
.sw-footer { display: flex; justify-content: space-between; gap: 16px; flex-wrap: wrap; font-size: 14px; color: #E3F4F0;
  margin-top: 28px; padding-top: 14px; border-top: 1px solid rgba(255, 255, 255, .1); }
.sw-footer span { display: inline-flex; align-items: center; gap: 8px; }

/* ---------- responsif ---------- */
@media (max-width: 900px) {
  .block-container { padding: 0 18px 24px 18px !important; }
  .sw-by { display: none; }
  [data-testid="stHorizontalBlock"]:not(.st-key-card_upload [data-testid="stHorizontalBlock"]) { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"]:not(.st-key-card_upload [data-testid="stHorizontalBlock"]) > [data-testid="stColumn"] {
    flex: 1 1 100% !important; min-width: 100% !important; width: 100% !important; }
}
@media (max-width: 560px) {
  .st-key-card_upload { padding: 18px; border-radius: 20px; }
  .sw-card, .sw-glass { padding: 20px; border-radius: 20px; }
  .st-key-card_upload [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  .st-key-card_upload [data-testid="stHorizontalBlock"] > div:nth-child(1) { flex: 1 1 100%; }
  .st-key-card_upload [data-testid="stHorizontalBlock"] > div:nth-child(2),
  .st-key-card_upload [data-testid="stHorizontalBlock"] > div:nth-child(3) { flex: 1 1 0; width: auto; min-width: 0; }
  .sw-cls { grid-template-columns: 134px minmax(0, 1fr) 38px; font-size: 13px; gap: 8px; }
  .sw-cls .nm { gap: 6px; }
  .sw-chip { flex: 1 1 100%; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""

# titik cahaya: (kiri %, bawah %, penundaan s, durasi s)
_FLIES = [(2, 12, 0, 13), (5, 45, 3, 16), (9, 8, 6, 12), (3, 70, 1, 17), (94, 20, 8, 14), (97, 6, 4, 15),
          (92, 48, 9, 13), (96, 72, 2, 18), (90, 35, 7, 12), (6, 28, 5, 16)]


def css_block() -> str:
    return f"<style>{CSS}</style>"


def pct(x: float, digits: int = 0) -> str:
    """0.783 -> '78%' (koma desimal gaya Indonesia bila digits > 0)."""
    return f"{x * 100:.{digits}f}%".replace(".", ",")


def num(n: int) -> str:
    """4009 -> '4.009'."""
    return f"{int(n):,}".replace(",", ".")


def size_text(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / 1024 / 1024:.1f} MB".replace(".", ",")
    return f"{max(1, round(n_bytes / 1024))} KB"


def header_html() -> str:
    flies = "".join(f'<i style="left:{x}%;bottom:{y}%;animation-delay:{d}s;animation-duration:{t}s"></i>'
                    for x, y, d, t in _FLIES)
    return (
        f'<div class="sw-fireflies" aria-hidden="true">{flies}</div>'
        '<div class="sw-header">'
        f'<div class="sw-brand"><span class="sw-logo">{svg("leaf", 22)}</span>'
        '<b>Pemeriksa<br>Kematangan Sawit</b></div>'
        '<span class="sw-by">Kelompok 1 · Pengenalan Pola</span></div>'
    )


def eyebrow_html() -> str:
    return f'<span class="sw-eyebrow">{svg("palette", 16)}Klasifikasi citra · warna, tekstur, dan SVM</span>'


def hero_html(bundle: dict) -> str:
    tm = bundle["test_metrics"]
    n_cls = len(bundle["class_names"])
    n_feat = bundle.get("n_features", 64)
    return (
        '<div class="sw-hero"><p class="sw-intro">Unggah foto buah kelapa sawit, lalu tekan Klasifikasi untuk melihat '
        'perkiraan tingkat kematangannya.</p>'
        '<div class="sw-chips">'
        f'<div class="sw-chip"><span class="ci">{svg("layers", 18)}</span><div><b>{n_cls} tingkat</b><span>kematangan</span></div></div>'
        f'<div class="sw-chip"><span class="ci">{svg("cpu", 18)}</span><div><b>{n_feat} fitur</b><span>warna dan tekstur</span></div></div>'
        f'<div class="sw-chip"><span class="ci">{svg("target", 18)}</span><div><b>{pct(tm["accuracy"], 1)}</b><span>akurasi pada data uji</span></div></div>'
        '</div></div>'
    )


def upload_label_html() -> str:
    return f'<div class="sw-label">{svg("camera", 20)}Foto buah sawit</div>'


def footer_html() -> str:
    return (f'<div class="sw-footer"><span>{svg("leaf", 16)}Klasifikasi Kematangan Sawit | Fitur warna, tekstur, dan SVM</span>'
            '<span>Pengenalan Pola · PSIK 24A · Universitas Negeri Medan</span></div>')


CSS_BTN_IDLE = """
.st-key-btn_classify button { background: rgba(255, 255, 255, .18) !important; color: #E3F4F0 !important; box-shadow: none !important; }
.st-key-btn_classify button p, .st-key-btn_classify button span { color: #E3F4F0 !important; }
"""


def idle_button_css() -> str:
    """Tombol Klasifikasi tampak redup bila belum ada foto (tetap bisa ditekan untuk menampilkan peringatan)."""
    return f"<style>{CSS_BTN_IDLE}</style>"


def empty_card_html() -> str:
    return (
        f'<div class="sw-card"><div class="sw-h2i"><span class="sw-ico">{svg("search", 22)}</span>'
        '<span class="sw-h2t">Hasil prediksi</span></div>'
        '<p>Belum ada hasil. Tingkat kematangan, skor keyakinan, dan skor tiap kelas akan tampil di sini '
        'setelah foto diperiksa.</p>'
        '<ol class="sw-steps">'
        f'<li><span class="n">{svg("upload", 18)}</span><div><small>Langkah 1</small>Unggah foto buah sawit</div></li>'
        f'<li><span class="n">{svg("search", 18)}</span><div><small>Langkah 2</small>Tekan tombol Klasifikasi</div></li>'
        f'<li><span class="n">{svg("clipboard", 18)}</span><div><small>Langkah 3</small>Baca hasil, lalu pastikan dengan penilaian petugas</div></li>'
        '</ol></div>'
    )


def result_card_html(res: dict, class_names: list[str]) -> str:
    """Kartu hasil: kelas, skor keyakinan, skala tingkat, skor tiap kelas, catatan keyakinan rendah, peringatan."""
    k = res["class_index"]
    label = res["label"]
    conf = res["confidence"]
    low = res["low_confidence"]
    probs = [float(res["probs"].get(n, 0.0)) for n in class_names]
    ring = BAR_LOW if low else "#34D399"
    offset = 226 * (1 - max(0.0, min(1.0, conf)))

    segs = "".join(
        f'<i class="{"on" if i == k else ""}" style="background:{CLASS_COLORS[i % 5]};color:{CLASS_COLORS[i % 5]};'
        f'animation-delay:{0.1 * i:.1f}s"></i>' for i in range(len(class_names)))

    rows = []
    for i, (name, p) in enumerate(zip(class_names, probs)):
        color = CLASS_COLORS[i % 5]
        rows.append(
            f'<div class="sw-cls{" top" if i == k else ""}"><span class="nm"><i style="background:{color}"></i>{escape(name)}</span>'
            f'<div class="track"><i style="width:{max(p * 100, 0.8):.1f}%;background:{color};animation-delay:{0.25 + 0.08 * i:.2f}s"></i></div>'
            f'<span>{pct(p)}</span></div>'
        )

    notes = ""
    if low:
        order = sorted(range(len(probs)), key=lambda i: -probs[i])
        a, b = order[0], order[1]
        notes += (
            f'<div class="sw-note info">{svg("info", 18)}<span><b>Keyakinan rendah:</b> model ragu antara '
            f'{escape(class_names[a])} ({pct(probs[a])}) dan {escape(class_names[b])} ({pct(probs[b])}). '
            'Coba foto dengan pencahayaan lebih baik atau periksa secara manual.</span></div>'
        )
    notes += (
        f'<div class="sw-note warn">{svg("warn", 18)}<span><b>Peringatan:</b> hasil ini hanya perkiraan awal, bukan '
        'pengganti penilaian petugas. Pastikan foto jelas dan pencahayaan cukup.</span></div>'
    )

    return (
        f'<div class="sw-card"><div class="sw-h2i"><span class="sw-ico">{svg("search", 22)}</span>'
        '<span class="sw-h2t">Hasil prediksi</span></div>'
        f'<div class="sw-badge" style="background:linear-gradient(135deg,{CLASS_COLORS[k % 5]},#FFFFFFAA 180%)">'
        f'<span class="bi">{svg("check", 28)}</span><div>'
        f'<div class="t">{escape(label)}</div>'
        f'<div class="s">Pola warna dan tekstur mirip buah {escape(label.lower())} · tingkat {k + 1} dari {len(class_names)}</div></div></div>'
        '<div class="sw-gauge"><div class="ring">'
        f'<svg class="r" viewBox="0 0 80 80"><circle class="bg" cx="40" cy="40" r="36"/>'
        f'<circle class="fg" cx="40" cy="40" r="36" style="stroke:{ring};stroke-dashoffset:{offset:.1f}"/></svg>'
        f'<div class="pc">{pct(conf)}</div></div>'
        f'<div class="tx"><b>Skor keyakinan model</b><span>Keyakinan model, bukan jaminan kebenaran</span></div></div>'
        f'<div class="sw-scale"><div class="seg">{segs}</div>'
        f'<div class="lbl"><span>{escape(class_names[0])}</span><span>{escape(class_names[-1])}</span></div></div>'
        f'<div class="sw-sub">{svg("chart", 16)}Skor tiap tingkat kematangan</div>'
        + "".join(rows) + notes + "</div>"
    )


def about_card_html(bundle: dict) -> str:
    tm = bundle["test_metrics"]
    p = bundle["params"]
    return (
        f'<div class="sw-glass"><div class="sw-h2i"><span class="sw-ico">{svg("info", 20)}</span>'
        '<span class="sw-h2t">Tentang model</span></div><div class="sw-kv">'
        f'<div><span class="ki">{svg("cpu", 17)}</span><div><small>Metode</small><span>Fitur warna (HSV), tekstur (GLCM, LBP), dan '
        f'Support Vector Machine (kernel {escape(str(p.get("kernel")))}, C = {escape(str(p.get("C")))})</span></div></div>'
        f'<div><span class="ki">{svg("database", 17)}</span><div><small>Data latih</small><span>{num(bundle["n_train"])} foto buah kelapa sawit, '
        'lima tingkat kematangan (Kamal et al., 2024)</span></div></div>'
        f'<div><span class="ki">{svg("chart", 17)}</span><div><small>Evaluasi</small><span>Akurasi {pct(tm["accuracy"], 1)}, '
        f'F1 makro {pct(tm["f1_macro"], 1)} pada {num(bundle["n_test"])} foto uji</span></div></div>'
        f'<div><span class="ki">{svg("warn", 17)}</span><div><small>Batasan</small><span>Dilatih dari satu dataset. Foto dengan kondisi sangat '
        'berbeda, atau objek yang bukan buah sawit, tetap diberi label sehingga hasilnya tidak boleh dianggap benar.</span></div></div>'
        '</div></div>'
    )
