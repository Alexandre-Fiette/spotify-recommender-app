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
.hero p {{ color: {MUTED}; font-size: 1.05rem; line-height: 1.5; max-width: 38rem; margin: .8rem 0 0; text-wrap: pretty; }}
.facts {{ display: flex; flex-wrap: wrap; gap: .3rem 1.4rem; margin-top: 1.1rem; color: {MUTED}; font-size: .92rem; }}
.facts b {{ color: {AMBER}; font: 700 1.2rem 'Bricolage Grotesque', sans-serif; margin-right: .3rem; }}
.song {{ min-width: 0; }}
.song .t {{ font: 600 1.12rem/1.25 'Bricolage Grotesque', sans-serif; color: {INK}; overflow-wrap: anywhere; }}
.song .a {{ color: {MUTED}; margin-top: .1rem; overflow-wrap: anywhere; }}
.song .why {{ font-size: .92rem; line-height: 1.45; margin-top: .6rem; color: {INK}; }}
.song .why b {{ color: {AMBER}; font-weight: 600; }}
.bar {{ height: 4px; border-radius: 2px; background: {LINE}; margin-top: .65rem; overflow: hidden; }}
.bar i {{ display: block; height: 100%; background: {CORAL}; border-radius: 2px; transform-origin: left; animation: grow .7s cubic-bezier(.2,.8,.2,1) both; }}
.listen {{ display: flex; flex-wrap: wrap; gap: 0 1.1rem; margin-top: .35rem; font-size: .9rem; }}
.listen a {{ display: inline-flex; align-items: center; min-height: 44px; color: {AMBER}; text-decoration: underline; text-underline-offset: 3px; }}
[class*="st-key-card"] {{ background: {SURFACE}; border-radius: 1rem; padding: 1.1rem 1.15rem .9rem; height: 100%; animation: rise .45s ease both; }}
[class*="st-key-pick_"] button, [class*="st-key-pick_"] button div {{ justify-content: flex-start; text-align: left; }}
[class*="st-key-pick_"] button p, [class*="st-key-seed_"] button p {{ text-align: left; overflow-wrap: anywhere; }}
[data-testid="stColumn"]:has([class*="st-key-card"]) > div {{ height: 100%; }}
[class*="st-key-card"] {{ gap: 0 !important; }}
[class*="st-key-card"] [data-testid="stElementContainer"]:last-child {{ margin-top: auto; }}
.stButton button, .stDownloadButton button {{ min-height: 44px; }}
.steps {{ list-style: none !important; margin: 0 !important; padding: 0 !important; }}
.steps li {{ position: relative; padding: 0 0 1.2rem 2rem !important; margin: 0 !important; }}
.steps li::before {{ content: ""; position: absolute; left: .3rem; top: .35rem; width: .8rem; height: .8rem; border-radius: 50%; background: {CORAL}; }}
.steps li:not(:last-child)::after {{ content: ""; position: absolute; left: .65rem; top: 1.3rem; bottom: -.2rem; width: 2px; background: {LINE}; }}
.steps li:first-child::before, .steps li:last-child::before {{ background: {AMBER}; }}
.foot {{ color: {MUTED}; font-size: .85rem; border-top: 1px solid {LINE}; margin-top: 2rem; padding-top: 1rem; line-height: 1.6; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} }}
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
