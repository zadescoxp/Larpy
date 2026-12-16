"""Smoke-test the actual desktop bridge with a temporary history file."""
from pathlib import Path
import os
import json
import tempfile
import time
import webview
from larpy.desktop import Bridge

with tempfile.TemporaryDirectory() as directory:
    bridge = Bridge(Path(directory) / "state.json")
    mtp = bool(os.getenv("LARPY_TEST_MTP"))
    qwen8 = bool(os.getenv("LARPY_TEST_QWEN8"))
    if qwen8:
        bridge.save({"model":"mlx-community/Qwen3-8B-4bit","profile":"Auto"})
    elif mtp or os.getenv("LARPY_TEST_MLX"):
        bridge.save({"model":"mlx-community/Qwen3.5-4B-MLX-4bit","profile":"Auto"})
    win = webview.create_window('Larpy · UI test',str(Path('larpy/ui/index.html').resolve()),
        js_api=bridge,width=1210,height=790,hidden=True)
    passed=[]
    def check():
        try:
            for _ in range(50):
                time.sleep(.2)
                if win.evaluate_js("!!document.querySelector('textarea')"):
                    break
            print(win.evaluate_js("document.body.innerText.slice(0,460)"), flush=True)
            assert win.evaluate_js("!!document.querySelector('textarea')"), "Bridge did not load"
            if mtp:
                assert win.evaluate_js("document.querySelector('.mtp').getAttribute('aria-pressed')") == "false"
                win.evaluate_js("document.querySelector('.mtp').click();true")
                time.sleep(.25)
                assert win.evaluate_js("document.querySelector('.mtp').getAttribute('aria-pressed')") == "true"
            question = "Write a 4-line Python function to add two numbers in a python code block. No other text."
            win.evaluate_js("""(()=>{const el=document.querySelector("textarea");
              Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(el, %s);
              el.dispatchEvent(new Event("input",{bubbles:true}));return true})()""" % json.dumps(question))
            time.sleep(.3)
            win.evaluate_js("document.querySelector('.send').click();true")
            for _ in range(100):
                time.sleep(.4)
                if win.evaluate_js("!!document.querySelector('.messageFooter')"):
                    break
            print(win.evaluate_js("document.body.innerText.slice(-380)"),flush=True)
            assert win.evaluate_js("!!document.querySelector('.messageFooter summary')")
            time.sleep(.5)
            assert bridge.load()['state']['sessions'][0]['messages'][-1]['stats']['tps'] > 0
            if qwen8 or mtp or os.getenv("LARPY_TEST_MLX"):
                stats = bridge.load()['state']['sessions'][0]['messages'][-1]['stats']
                assert stats['backend'] == ("Larpy Metal MTP" if mtp else "MLX")
                if qwen8:
                    assert stats["metal"]["cache_mib"] > 0
                    if os.getenv("LARPY_TEST_DRAFT"):
                        assert stats["metal"]["draft_depth"] in (2, 3)
                        assert win.evaluate_js("document.querySelector('details small').textContent.includes('Qwen3 0.6B draft')")
                    assert win.evaluate_js("document.querySelector('details small').textContent.includes('idle cache limit')")
                if mtp:
                    assert stats["proposed"] > 0
                    assert win.evaluate_js("document.querySelector('details small').textContent.includes('draft tokens accepted')")
                assert win.evaluate_js("!!document.querySelector('.snippet .hljs-keyword')")
                print(stats)
            if mtp and os.getenv("LARPY_TEST_COMPARE"):
                win.evaluate_js("[...document.querySelectorAll('nav button')].find(b=>b.textContent==='Benchmarks').click();true")
                time.sleep(.3)
                win.evaluate_js("document.querySelector('.decoderTabs button:last-child').click();true")
                time.sleep(.3)
                win.evaluate_js("document.querySelector('dialog .actions .primary').click();true")
                for _ in range(180):
                    time.sleep(.4)
                    if win.evaluate_js("document.querySelectorAll('dialog .result').length===2"):
                        break
                print(win.evaluate_js("document.querySelector('dialog').innerText"), flush=True)
                assert win.evaluate_js("document.querySelectorAll('dialog .result').length===2")
                win.evaluate_js("document.querySelector('.result button').click();true")
                time.sleep(.4)
                assert win.evaluate_js("document.querySelector('.mtp').getAttribute('aria-pressed')") == "false"
            passed.append(True)
        finally:
            win.destroy()
    webview.start(check)
    bridge._engine.close()
    assert passed
