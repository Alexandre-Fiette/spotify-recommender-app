"""Habillage de l'app. Les couleurs de base viennent de .streamlit/config.toml."""
from base64 import b64encode

CORAL, AMBER, INK, MUTED, LINE, SURFACE, BG = (
    "#FF7A62", "#FFB86B", "#F6F0E8", "#B5ABC6", "#3A3350", "#211C30", "#15121F",
)

CSS = f"""
<style>
.stMain .block-container {{ max-width: 60rem; padding: 1.5rem 1.25rem 4rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3 {{ letter-spacing: -0.02em; text-wrap: balance; }}
.brand {{ display: flex; align-items: center; gap: .6rem; font: 700 1.25rem 'Bricolage Grotesque', sans-serif; color: {INK}; }}
.brand img {{ width: 2rem; height: 2rem; flex: none; }}
.hero h1 {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: clamp(2.1rem, 7vw, 3.7rem); line-height: 1.02; font-weight: 700; margin: 0; padding: .5rem 0 0; }}
.hero p {{ color: {MUTED}; font-size: 1.05rem; line-height: 1.4; margin: .5rem 0 0; }}
.listen {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem; font-size: .9rem; }}
.listen a {{ display: inline-flex; align-items: center; min-height: 44px; color: {AMBER}; text-decoration: none; border: 1px solid {LINE}; border-radius: 99px; padding: 0 .95rem; }}
[class*="st-key-pick_"] button, [class*="st-key-pick_"] button div {{ justify-content: flex-start; text-align: left; }}
[class*="st-key-pick_"] button p, [class*="st-key-seed_"] button p {{ text-align: left; overflow-wrap: anywhere; }}
.stButton button, .stDownloadButton button {{ min-height: 44px; }}
.stMain .st-key-orbit {{ position: relative; display: block !important; flex: none !important; height: 430px !important; min-height: 430px; }}
.st-key-orbit::before {{ content: ""; position: absolute; inset: 0; pointer-events: none; background:
  radial-gradient(closest-side at 50% 50%, transparent 44%, {LINE} 44.4%, transparent 45%), radial-gradient(closest-side at 50% 50%, transparent 79%, {LINE} 79.4%, transparent 80%); }}
.st-key-orbit [class*="st-key-bub_"] {{ position: absolute; left: var(--x); top: var(--y); width: calc(var(--s) * var(--k)); height: calc(var(--s) * var(--k));
  transform: translate(-50%, -50%); --k: 1; }}
.st-key-orbit .stButton, .st-key-orbit .stTooltipIcon, .st-key-orbit .stTooltipHoverTarget {{ width: 100%; height: 100%; }}
.st-key-orbit button {{ width: 100%; height: 100%; min-height: 0; padding: .35rem; border: 0; border-radius: 50%; background: var(--c); color: {BG};
  animation: pop .5s cubic-bezier(.2,1.3,.4,1) both, float 6s ease-in-out infinite alternate; animation-delay: var(--w), var(--w); }}
.st-key-orbit button:hover, .st-key-orbit button:focus, .st-key-orbit button:active {{ background: var(--c); color: {BG}; filter: brightness(1.12); }}
.st-key-orbit button:focus-visible {{ outline: 3px solid {INK}; outline-offset: 3px; }}
.st-key-orbit button p {{ font-size: .75rem; line-height: 1.12; font-weight: 700; overflow-wrap: anywhere; }}
.st-key-orbit button p em {{ display: block; font-style: normal; font-weight: 500; font-size: .73rem; margin-top: .15rem; }}
.panel {{ display: grid; gap: .2rem; }}
.panel .t {{ font: 700 1.5rem/1.15 'Bricolage Grotesque', sans-serif; color: {INK}; overflow-wrap: anywhere; }}
.panel .a {{ color: {MUTED}; }}
.panel .say, .say {{ font-size: 1.05rem; line-height: 1.45; margin-top: .6rem; color: {INK}; text-wrap: pretty; }}
.say b {{ color: var(--c, {AMBER}); }}
.st-key-panel {{ background: {SURFACE}; border-radius: 1.25rem; padding: 1.25rem; }}
.crowd {{ display: grid; grid-template-columns: repeat(10, 1fr); gap: .5rem .3rem; max-width: 21rem; margin-top: .9rem; }}
.crowd i {{ position: relative; height: 2rem; --p: {LINE}; }}
.crowd i.on {{ --p: var(--c); animation: pop .45s cubic-bezier(.2,1.3,.4,1) var(--d) both; }}
.crowd i::before, .crowd i::after {{ content: ""; position: absolute; left: 50%; transform: translateX(-50%); background: var(--p); }}
.crowd i::before {{ top: 0; width: .75rem; height: .75rem; border-radius: 50%; }}
.crowd i::after {{ bottom: 0; width: 1.25rem; height: 1.05rem; border-radius: .65rem .65rem .25rem .25rem; }}
.crowd.small {{ grid-template-columns: repeat(20, 1fr); gap: .3rem .15rem; }}
.crowd.small i {{ height: 1.05rem; }}
.crowd.small i::before {{ width: .4rem; height: .4rem; }}
.crowd.small i::after {{ width: .7rem; height: .55rem; border-radius: .35rem .35rem .15rem .15rem; }}
.line {{ list-style: none !important; margin: .5rem 0 0 !important; padding: 0 !important; }}
.line li {{ position: relative; display: grid; grid-template-columns: 3.5rem 1fr; gap: 1rem; min-height: 6.6rem; margin: 0 !important; padding: 0 !important;
  animation: rise .5s ease var(--w) both; }}
.line li > i {{ position: relative; z-index: 1; width: 3.5rem; height: 3.5rem; border-radius: 50%; background: var(--c); color: {BG}; display: grid; place-items: center;
  font: 700 1.35rem 'Bricolage Grotesque', sans-serif; }}
.line li:not(:last-child)::before {{ content: ""; position: absolute; left: 1.5rem; top: 1.75rem; bottom: -1.75rem; width: .5rem; background: linear-gradient(var(--c), var(--n)); }}
.line .t {{ font: 700 1.25rem/1.2 'Bricolage Grotesque', sans-serif; color: {INK}; overflow-wrap: anywhere; }}
.line .a {{ color: {MUTED}; }}
.line .hop {{ color: {MUTED}; font-size: .92rem; padding-bottom: 1.3rem; }}
.line .hop b {{ color: var(--c); }}
.line summary {{ display: inline-flex; align-items: center; min-height: 44px; color: {AMBER}; cursor: pointer; font-size: .92rem; }}
.line summary::after {{ content: "+"; margin-left: .4rem; }}
.line details[open] summary::after {{ content: "−"; }}
[data-testid="stDialog"] .st-key-panel {{ background: none; padding: 0; }}
.big {{ padding-top: .75rem; font: 700 clamp(1.7rem, 6vw, 2.6rem)/1.1 'Bricolage Grotesque', sans-serif; color: {INK}; letter-spacing: -.02em; text-wrap: balance; }}
.duo {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr)); gap: 1rem; margin-top: 1.2rem; }}
.duo > div {{ background: {SURFACE}; border-radius: 1.25rem; padding: 1.25rem; }}
.duo .say {{ margin-top: 0; }}
.score {{ display: grid; gap: .9rem; margin-top: 1rem; }}
.score div {{ display: grid; grid-template-columns: 1fr auto; gap: .3rem 1rem; align-items: end; color: {INK}; }}
.score b {{ font: 700 1.6rem/1 'Bricolage Grotesque', sans-serif; }}
.score s {{ grid-column: 1 / -1; height: 1.1rem; border-radius: .4rem; background: var(--c); width: max(4px, var(--v)); transform-origin: left; animation: grow .8s cubic-bezier(.2,.8,.2,1) both; }}
@media (min-width: 960px) {{ .stMain .st-key-orbit {{ height: 540px !important; }} .st-key-orbit [class*="st-key-bub_"] {{ --k: 1.25; }}
  .st-key-orbit button p {{ font-size: .95rem; }} .st-key-orbit button p em {{ font-size: .82rem; }} }}
@media (max-width: 359px) {{ .st-key-controls {{ gap: .4rem !important; }} .st-key-controls button {{ padding: 0 .5rem; }} .st-key-page button {{ padding: 0 .55rem; }} .st-key-orbit [class*="st-key-bub_"] {{ --k: .86; }} .st-key-orbit button p {{ font-size: .69rem; }} }}
.st-key-go button, .st-key-go button:hover, .st-key-go button:active, .st-key-go button:focus {{ color: {BG}; }}
.st-key-go button p {{ font-weight: 600; }}
.foot {{ color: {MUTED}; font-size: .85rem; border-top: 1px solid {LINE}; margin-top: 2rem; padding-top: 1rem; line-height: 1.6; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} }}
@keyframes pop {{ from {{ opacity: 0; transform: scale(.4); }} }}
@keyframes float {{ to {{ translate: 0 6px; }} }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(10px); }} }}
[data-testid="InputInstructions"] {{ display: none; }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
</style>
"""

# Le signe : une voie droite, et une voie qui bifurque.
_SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none" stroke-width="3.4" stroke-linecap="round">
<path d="M9 28V4" stroke="{INK}"/><path d="M9 21c0-7 13-5 13-13" stroke="{CORAL}"/>
<circle cx="22" cy="5.5" r="2.6" fill="{AMBER}"/></svg>"""
LOGO = f'<img alt="" src="data:image/svg+xml;base64,{b64encode(_SVG.encode()).decode()}">'
