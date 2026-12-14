import time

import gradio as gr
import torch

from src.heatmap import plot_attention_map
from src.registry import BPE, LOCK, REGISTRY, load
from src.selection import select
from src.studio import MODEL_LABELS, HEADER, comparison, description, diagnostic
from src.bertviz_visualization import SessionTrace, viewer_html
from src.registry import ROOT


def generate(adapter, prompt, temp, k, n, length):
    if not (0.2 <= temp <= 1.1 and 1 <= k <= 60 and 1 <= n <= 12 and 1 <= length <= 400):
        raise ValueError("Paramètres hors limites")
    return select(adapter.sample(prompt, length, n, temp, k), prompt)


def error_message(exc):
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)) or "allocate memory" in str(exc):
        return "Mémoire insuffisante. Réduisez le nombre de candidats ou la longueur."
    return str(exc)[:350]


def run_pipeline(name, prompt, auto_mode, temp, top_k, n_cand, max_toks, layer_choice, head_choice, cache=None, limit=512, *, render=True):
    with LOCK:
        try:
            adapter = load(name)
            if not prompt or not prompt.strip():
                prompt = EXAMPLES[0][0]
            if auto_mode:
                long_prompt = sum(bool(l.strip()) for l in prompt.splitlines()) >= 3
                temp, top_k, n_cand, max_toks = adapter.auto[int(long_prompt)]
            start = time.perf_counter()
            code, status = generate(adapter, prompt, temp, int(top_k), int(n_cand), int(max_toks))
            elapsed = time.perf_counter() - start
            diag = (f"{MODEL_LABELS[name]} · {adapter.device.upper()} · {status}\nT={temp:.2f} · K={top_k} · N={n_cand} · "
                    f"{max_toks} {adapter.unit} · {elapsed:.2f} s\n"
                    "L’AST ne garantit pas la correction fonctionnelle.")
            if adapter.fallback:
                diag += "\n" + adapter.fallback
        except Exception as exc:
            return "", diagnostic(f"{MODEL_LABELS.get(name, name)} - {error_message(exc)}"), None, None
        try:
            fig = plot_attention_map(adapter, code, layer_choice, head_choice, cache, limit) if render else None
        except Exception as exc:
            fig = None
            diag += "\nAttention indisponible — " + error_message(exc)
        return code, diagnostic(diag), fig, (name, code)


def update_attention_only(name, result, layer, head, cache=None, limit=512):
    if not result or result[0] != name or not result[1]:
        return None
    with LOCK:
        try:
            return plot_attention_map(load(name), result[1], layer, head, cache, limit)
        except Exception as exc:
            gr.Warning(error_message(exc))
            return None


def select_model(name):
    cls = REGISTRY[name]
    _, layers, heads, _, window = cls.shape
    temp, k, n, length = cls.defaults
    choices = [f"Couche {i+1}" for i in range(layers)]
    heads_list = [f"Moyenne ({heads} têtes)"] + [f"Tête {i+1}" for i in range(heads)]
    return (description(cls), gr.update(choices=choices, value=choices[-1]),
            gr.update(choices=heads_list, value=heads_list[0]), temp, k, n,
            gr.update(value=length, maximum=150 if cls is BPE else min(window, 400),
                      label=f"Nouveaux tokens ({cls.unit})"),
            "", diagnostic(cls.missing()) if cls.missing() else "", None, None)


EXAMPLES = [
    ["def to_bytes(data, encoding='utf-8'):\n    if isinstance(data, bytes):\n        return data\n"],
    ["def parse_headers(lines):\n    headers = {}\n    for line in lines:\n"],
    ["def safe_int(value, default=0):\n    try:\n"],
    ["def ensure_dir(path):\n    import os\n    if not os.path.exists(path):\n"],
    ["class BufferReader:\n    def __init__(self, stream, size=1024):\n"],
]

def compare_all(prompt):
    results = []
    for cls in REGISTRY.values():
        code, report, _, _ = run_pipeline(cls.name, prompt, True, *cls.defaults,
                                          "Couche 1", "Moyenne", render=False)
        results.extend([code, report])
    return results


def explore(name, result, cache, limit, local, kind):
    if not result or name != result[0]:
        return diagnostic("Générez d’abord du code avec ce modèle.")
    try:
        trace = cache.get(name, result[1], min(int(limit), 96))
        return f"<p>{trace.notice}</p>" + viewer_html(trace, kind, local)
    except Exception as exc:
        return diagnostic(error_message(exc))


def clear_views():
    return [""] * 3


def refresh(name):
    return description(REGISTRY[name])


def example_button(label, text):
    gr.Button(label, size="sm").click(lambda: text, outputs=prompt_box, queue=False)


TITLE = "nanoGPT Studio"
theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=["Segoe UI", "sans-serif"],
                       font_mono=["Consolas", "monospace"])
css = (ROOT / "src/studio.css").read_text(encoding="utf-8")
events = dict(concurrency_id="inference", concurrency_limit=1)
VIEWS = [
    ("Head View · BertViz", "head", "Survolez une requête ou une clé pour isoler ses liens. Activez les têtes par couleur."),
    ("Model View · BertViz", "model", "Chaque miniature représente une tête. Sélectionnez-la pour examiner ses connexions."),
    ("Neuron View · Q/K", "neuron", "Adaptation personnalisée. Chaque dimension contribue par Qᵈ × Kᵈ / √dₖ au score avant masque et softmax. Les clés futures sont masquées."),
]

with gr.Blocks(title=TITLE) as demo:
    result = gr.State(None)
    cache = gr.State(SessionTrace(), time_to_live=1800)
    with gr.Row(equal_height=True):
        with gr.Column(scale=2, min_width=290):
            gr.HTML(HEADER)
        with gr.Column(min_width=280):
            selector = gr.Dropdown(choices=[(label, key) for key, label in MODEL_LABELS.items()],
                                   value=BPE.name, label="Modèle actif", filterable=False)
    details = gr.HTML(description(BPE))
    with gr.Tabs(selected="generate") as tabs:
        with gr.Tab("Génération de code", id="generate"):
            with gr.Row(equal_height=True):
                with gr.Column(elem_classes="panel", min_width=280):
                    gr.HTML("<h3><span>01</span>Amorce Python</h3>")
                    prompt_box = gr.Code(value=EXAMPLES[0][0], language="python", lines=8,
                                         max_lines=16, show_label=False, interactive=True)
                    with gr.Row(elem_classes="samples"):
                        for label, example in zip(["Octets", "En-têtes", "Entier", "Dossier", "Classe"], EXAMPLES):
                            example_button(label, example[0])
                    auto_chk = gr.Checkbox(value=True, label="Réglage automatique selon l’amorce")
                    with gr.Accordion("Réglages manuels avancés", open=False):
                        gr.Markdown("Décochez le réglage automatique pour appliquer ces valeurs.")
                        temp_sl = gr.Slider(.2, 1.1, value=.52, step=.02, label="Température")
                        topk_sl = gr.Slider(5, 60, value=20, step=1, label="Top-K")
                        ncand_sl = gr.Slider(2, 12, value=8, step=1, label="Candidats · Best-of-N")
                        maxtok_sl = gr.Slider(30, 150, value=75, step=5, label="Nouveaux tokens BPE")
                    with gr.Row():
                        run_btn = gr.Button("Générer et analyser", variant="primary", scale=2, elem_id="run")
                        reset = gr.Button("Réinitialiser")
                with gr.Column(elem_classes="panel", min_width=280):
                    gr.HTML("<h3><span>02</span>Code généré</h3>")
                    code_out_box = gr.Code(language="python", lines=9, max_lines=18, interactive=False,
                                           buttons=["copy", "download"], show_label=False)
                    gr.HTML("<h3>Diagnostic de génération</h3>")
                    diag_box = gr.HTML(diagnostic(""))
                    jump = gr.Button("Explorer l’attention  →")
        with gr.Tab("Interprétabilité mécaniste", id="interpret"):
            gr.Markdown("Analyse du **code affiché** après sélection et éventuelle réparation AST, ou de la sortie brute signalée. "
                        "Les poids décrivent les connexions. Une ablation reste nécessaire pour tester leur rôle causal.")
            with gr.Row():
                limit = gr.Slider(8, 512, value=64, step=1, label="Derniers tokens · plafond interactif de 96 hors heatmap")
                local = gr.Checkbox(label="Forcer les vues locales sans BertViz", value=False)
            with gr.Tabs():
                with gr.Tab("Attention Heatmap"):
                    gr.Markdown("Chaque ligne répartit l’attention d’une requête entre les clés accessibles. "
                                "Espace (· sur la carte, ␠ dans les vues interactives), retour à la ligne (↵), tabulation (⇥). Les sous-mots BPE gardent leur notation native.")
                    with gr.Row():
                        layer_dd = gr.Dropdown([f"Couche {i}" for i in range(1, 9)], value="Couche 8", label="Couche")
                        head_dd = gr.Dropdown(["Moyenne (8 têtes)"] + [f"Tête {i}" for i in range(1, 9)],
                                              value="Moyenne (8 têtes)", label="Tête")
                        download = gr.Button("Télécharger la carte PNG")
                    attn_plot = gr.Plot(show_label=False, format="png", elem_id="heatmap")
                viewers = []
                for title, kind, explanation in VIEWS:
                    with gr.Tab(title):
                        gr.Markdown(explanation)
                        open_view = gr.Button("Afficher " + title.split(" ·")[0], variant="primary")
                        html = gr.HTML()
                        viewers.append(html)
                        open_view.click(explore, [selector, result, cache, limit, local, gr.State(kind)], html, **events)
        with gr.Tab("Comparaison des modèles", id="compare"):
            gr.HTML(comparison())
            gr.Markdown("Même amorce, réglages automatiques propres à chaque modèle. Durées hors chargement et visualisation. "
                        "Les budgets et unités de tokenisation diffèrent.")
            shared = gr.Code(language="python", label="Amorce commune", value=EXAMPLES[0][0], lines=4, interactive=True)
            with gr.Row():
                gr.Button("Reprendre l’amorce de génération").click(lambda x: x, prompt_box, shared)
                compare = gr.Button("Comparer les trois modèles", variant="primary")
            comparison_outputs = []
            with gr.Row():
                for label in MODEL_LABELS.values():
                    with gr.Column(elem_classes="panel", min_width=275):
                        gr.HTML(f"<h3>{label}</h3>")
                        comparison_outputs.extend([gr.Code(language="python", lines=10, interactive=False,
                                                           show_label=False), gr.HTML()])
            compare.click(compare_all, shared, comparison_outputs, **events).then(refresh, selector, details)

    outputs = [code_out_box, diag_box, attn_plot, result]
    controls = [details, layer_dd, head_dd, temp_sl, topk_sl, ncand_sl, maxtok_sl]
    changed = selector.input(select_model, selector, controls + outputs, **events)
    changed.then(clear_views, outputs=viewers).then(SessionTrace, outputs=cache)
    reset.click(lambda name: [EXAMPLES[0][0], True, *select_model(name), SessionTrace(), *clear_views()],
                selector, [prompt_box, auto_chk, *controls, *outputs, cache, *viewers], **events)
    run_btn.click(run_pipeline, [selector, prompt_box, auto_chk, temp_sl, topk_sl, ncand_sl,
                                 maxtok_sl, layer_dd, head_dd, cache, limit], outputs, **events
                  ).then(clear_views, outputs=viewers).then(refresh, selector, details)
    for event in (layer_dd.input, head_dd.input, limit.release):
        event(update_attention_only, [selector, result, layer_dd, head_dd, cache, limit], attn_plot, **events)
    limit.change(clear_views, outputs=viewers)
    local.input(clear_views, outputs=viewers)
    jump.click(lambda: gr.update(selected="interpret"), outputs=tabs)
    download.click(None, js="""() => {
        const img = document.querySelector('#heatmap img');
        if (img) { const a=document.createElement('a'); a.download='attention.png'; a.href=img.src; a.click(); }
    }""")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    demo.launch(server_name="127.0.0.1", theme=theme, css=css,
                js="() => document.body.classList.add('dark')")
