import React from "react";
import { Marked } from "marked";
import DOMPurify from "dompurify";
import hljs from "highlight.js/lib/common";
import dart from "highlight.js/lib/languages/dart";
import scala from "highlight.js/lib/languages/scala";
hljs.registerLanguage("dart", dart);
hljs.registerLanguage("scala", scala);
const names = {
  js: "javascript",
  jsx: "javascript",
  py: "python",
  tsx: "typescript",
  ts: "typescript",
  sh: "bash",
  shell: "bash",
  zsh: "bash",
  "c++": "cpp",
  "c#": "csharp",
  rs: "rust",
  html: "xml",
  yml: "yaml",
  plaintext: "text",
  txt: "text",
};
const parser = new Marked({
  breaks: true,
  renderer: {
    html() {
      return "";
    },
    code({ text, lang }) {
      const hint = lang?.trim().split(/\s/)[0].toLowerCase() || "";
      let language = Object.hasOwn(names, hint) ? names[hint] : hint;
      if (!hint && text.length < 12000) {
        if (
          /^(?:class \w+.*:|(?:async )?def \w+\(|from \w+ import )/m.test(text)
        )
          language = "python";
        else if (
          /^(?:const |let |function |export (?:const|function) )/m.test(text)
        )
          language = "javascript";
      }
      const known =
        /^[\w+-]+$/.test(language) && hljs.listLanguages().includes(language);
      const label =
        hint === "html"
          ? "HTML"
          : known
            ? hljs.getLanguage(language).name
            : "Plain text";
      const highlighted = hljs.highlight(text, {
        language: known && text.length <= 65000 ? language : "plaintext",
        ignoreIllegals: true,
      }).value;
      return (
        '<div class="snippet"><div class="codeHead"><span>' +
        label +
        '</span><button type="button">Copy code</button></div><pre><code>' +
        highlighted +
        "</code></pre></div>"
      );
    },
  },
});
export async function copyPlain(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const el = document.createElement("textarea");
    el.value = text;
    el.style.position = "fixed";
    el.style.top = "-1000px";
    document.body.append(el);
    el.select();
    try {
      return document.execCommand("copy");
    } finally {
      el.remove();
    }
  }
}
async function handleCopy(event) {
  const btn = event.target.closest(".codeHead button");
  if (!btn) return;
  const source = btn.closest(".snippet").querySelector("code").textContent;
  btn.textContent = (await copyPlain(source)) ? "Copied!" : "Copy failed";
  setTimeout(() => (btn.textContent = "Copy code"), 1600);
}
export const Markdown = React.memo(function Markdown({ text }) {
  const html = DOMPurify.sanitize(parser.parse(text), {
    ALLOWED_TAGS:
      "p ol ul li strong em b i s code pre blockquote h1 h2 h3 h4 br hr table thead tbody th td tr div span button".split(
        " ",
      ),
    ALLOWED_ATTR: ["class", "type"],
    ALLOW_DATA_ATTR: false,
  });
  return (
    <div
      className="markdown"
      onClick={handleCopy}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
});
