"""Exercise Gradio preprocessing, state and component updates without a network."""
import asyncio

from gradio.state_holder import SessionState

from app import EXAMPLES, demo, explore, run_pipeline, select_model, selector, update_attention_only
from src.registry import Agbiaa, BPE, Optimal, REGISTRY


def test_gradio_switch():
    async def exercise():
        state = SessionState(demo)

        async def call(fn, *values):
            if fn in (run_pipeline, update_attention_only):
                values = (*values, None, 64)
            index = next(i for i, dep in demo.fns.items() if dep.fn is fn)
            response = await demo.process_api(index, list(values), state=state)
            return response["data"]

        expected = [
            ("nanoGPT BPE", BPE.name),
            ("nanoGPT Char-Level - 6 couches", Optimal.name),
            ("nanoGPT Char-Level - 8 couches", Agbiaa.name),
        ]
        assert selector.choices == expected
        for label, key in expected:
            cls = REGISTRY[key]
            updates = await call(select_model, cls.name)
            assert label in updates[0]
            assert updates[-4] in ("", None) and updates[-2] is None
            layer, head = updates[1]["value"], updates[2]["value"]
            assert (await call(update_attention_only, cls.name, None, layer, head))[0] is None
            if cls.missing():
                assert cls.missing() in updates[-3]
                continue
            result = await call(run_pipeline, cls.name, EXAMPLES[0][0], False,
                                .6, 10, 2, 30, layer, head)
            assert result[0] and result[2], result[1]
            assert label in result[1]
            for index, dep in demo.fns.items():
                if dep.fn is explore:
                    response = await demo.process_api(index, [key, None, None, 24, True, None], state=state)
                    assert 'sandbox="allow-scripts"' in response["data"][0]
            new_plot = await call(update_attention_only, cls.name, None, "Couche 1", "Tête 1")
            assert new_plot[0] and new_plot[0] != result[2]

    asyncio.run(exercise())
