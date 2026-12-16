import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import { Markdown, copyPlain } from "./code";
import { autoTitle, matchesChat } from "./titles.mjs";
import {
  PanelLeft,
  SquarePen,
  Search,
  Boxes,
  ChartNoAxesCombined,
  ChevronDown,
  Plus,
  ArrowUp,
  Square,
  Check,
  X,
  Copy,
  Trash2,
  RefreshCw,
  Activity,
  MessageSquare,
  FileText,
  Lightbulb,
  CodeXml,
  PenLine,
  Cpu,
  Zap,
  LockKeyhole,
  SlidersHorizontal,
  Feather,
  Layers,
  Scale,
  WandSparkles,
  ArrowRight,
  RotateCcw,
  Settings,
  Paperclip,
  Infinity as Meta,
  Box,
  LoaderCircle,
  File,
} from "lucide-react";
import { Cat } from "./cat";
import "./style.css";

const api = () => window.pywebview.api;
const defaults = {
  sessions: [],
  model: "",
  profile: "Auto",
  mtp: false,
  metrics: true,
  motion: true,
  results: {},
};
const profiles = [
  ["Auto", "Uses your model benchmark", WandSparkles],
  ["Balanced", "4K context · 512 batch", Scale],
  ["Low memory", "2K context · 128 batch", Feather],
  ["Long context", "8K context · 512 batch", Layers],
];
const suggestions = [
  [CodeXml, "Write code", "Write a Python function that "],
  [PenLine, "Help me write", "Help me write a "],
  [Lightbulb, "Brainstorm", "Brainstorm five ideas for "],
  [FileText, "Summarize", "Summarize this in three bullet points:\n\n"],
];
const isMLX = (n) => n?.startsWith("mlx-community/");
const modelName = (n) =>
  isMLX(n)
    ? n
        .split("/")[1]
        .replace(/(-MLX)?-\d+bit$/i, "")
        .replace(/-it$/i, "")
        .replace(/^gemma-4-e(\d)b$/i, "Gemma 4 E$1B")
        .replace(/^Qwen(.*)-(\d+B)$/, "Qwen $1 $2")
    : n
        ?.split(":")[0]
        .replace(/^llama(\d)/, "Llama $1")
        .replace(/^qwen(\d)/, "Qwen $1")
        .replace("-coder", " Coder") || "Select model";
const tag = (n) =>
  isMLX(n)
    ? "MLX"
    : n
        ?.split(":")[1]
        ?.replace(/b(?=-|$)/, "B")
        .replace("-mlx", " MLX");
const gb = (n) => (n ? (n / 1e9).toFixed(2) + " GB" : "—");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const id = () => crypto.randomUUID();
const cmdKey = navigator.platform.includes("Mac") ? "⌘" : "Ctrl";
function IconBtn({ icon: I, label, children, ...props }) {
  return (
    <button className="icon" title={label} aria-label={label} {...props}>
      {I ? <I size={18} /> : children}
    </button>
  );
}
function Mark({ model }) {
  return model?.startsWith("llama") ? (
    <Meta size={23} strokeWidth={2.6} color="#599aff" />
  ) : (
    <Box size={19} color="#78aaff" />
  );
}
function Selector({ models, model, select, disabled }) {
  const [open, set] = useState(false);
  return (
    <div className="anchor">
      <button
        className="modelSelect"
        disabled={disabled}
        onClick={() => set(!open)}
        aria-expanded={open}
      >
        <Mark model={model} />
        {modelName(model)}
        {model && <span className="tag">{tag(model)}</span>}
        <ChevronDown size={15} />
      </button>
      {open && (
        <Popover onClose={() => set(false)}>
          <div className="eyebrow">Local chat models</div>
          {models.map((m) => (
            <button
              className="option"
              key={m.name}
              onClick={() => {
                select(m.name);
                set(false);
              }}
            >
              <Mark model={m.name} />
              <div>
                {modelName(m.name)} {tag(m.name)}
                <small>
                  {isMLX(m.name) ? "MLX" : "Ollama"} · {m.quantization} ·{" "}
                  {gb(m.size_bytes)}
                </small>
              </div>
              {m.name === model && <Check size={16} />}
            </button>
          ))}
          {!models.length && (
            <p>Add a local text model or a supported local MLX snapshot.</p>
          )}
        </Popover>
      )}
    </div>
  );
}
function Popover({ children, onClose, up = false }) {
  const ref = useRef();
  useEffect(() => {
    const click = (e) => {
      if (!ref.current?.parentElement.contains(e.target)) onClose();
    };
    const key = (e) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("pointerdown", click);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("pointerdown", click);
      document.removeEventListener("keydown", key);
    };
  }, []);
  return (
    <div className={"popover " + (up ? "up" : "")} ref={ref}>
      {children}
    </div>
  );
}
function CopyText({ text }) {
  const [ok, set] = useState(false);
  async function copy() {
    if (!(await copyPlain(text))) return;
    set(true);
    setTimeout(() => set(false), 1600);
  }
  return (
    <IconBtn
      label={ok ? "Copied" : "Copy response"}
      icon={ok ? Check : Copy}
      onClick={copy}
    />
  );
}
function Message({ item, streaming, metrics, retry }) {
  const s = item.stats;
  if (item.role === "user")
    return (
      <div className="user">
        {item.filename && (
          <small>
            <Paperclip size={14} /> {item.filename}
          </small>
        )}
        {item.display || item.content}
      </div>
    );
  return (
    <div className="assistant">
      <Cat small talking={streaming} />
      <div className="body">
        {item.content ? (
          <Markdown text={item.content} />
        ) : streaming ? (
          <span className="typing">
            <i />
            <i />
            <i />
          </span>
        ) : null}
        {item.error && <p className="error">{item.error}</p>}
        {item.stopped && <small>Generation stopped</small>}
        {s?.truncated && <small>Response reached the generation limit.</small>}
        {!streaming && (
          <div className="messageFooter">
            {item.content && <CopyText text={item.content} />}
            {retry && (
              <IconBtn label="Retry" icon={RotateCcw} onClick={retry} />
            )}
            {s && metrics && (
              <details>
                <summary>
                  <Activity size={14} /> {s.tps ?? "—"} tok/s · {s.tokens}{" "}
                  tokens · {s.first ?? "—"}s to first token
                </summary>
                <small>
                  {s.prefill ?? "—"} prompt tok/s · {s.load}s load · {s.seconds}
                  s total · {s.profile || item.profile}
                  {s.backend === "Larpy Metal MTP" && (
                    <>
                      {" "}· Metal MTP · {gb(s.peak)} peak · {s.accepted} of{" "}
                      {s.proposed} draft tokens accepted
                    </>
                  )}
                  {s.backend === "MLX" && (
                    <>
                      {" "}
                      · MLX · {gb(s.peak)} peak · {s.cached} cached tokens
                    </>
                  )}
                  {s.metal && (
                    <>
                      {" "}· {s.metal.device} · {s.metal.cache_mib} MiB idle cache limit ·{" "}
                      {s.metal.draft_depth
                        ? `Qwen3 0.6B draft · depth ${s.metal.draft_depth} · ${s.metal.draft_accepted} tokens accepted`
                        : !s.metal.calibrated
                        ? "tuning Metal schedule"
                        : s.metal.stride
                          ? `dispatch every ${s.metal.stride} layers`
                          : "stock MLX dispatch"}
                    </>
                  )}
                </small>
              </details>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
function Modal({ title, close, children }) {
  const ref = useRef();
  useEffect(() => {
    ref.current.showModal();
    ref.current.querySelector("input")?.focus();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <section>
        <header>
          <h2>{title}</h2>
          <IconBtn label="Close" icon={X} onClick={close} />
        </header>
        {children}
      </section>
    </dialog>
  );
}
function Library({ models, refresh, select }) {
  const [filter, set] = useState("All"),
    [busy, loading] = useState(false);
  return (
    <>
      <div className="filters">
        {["All", "Ollama", "Hugging Face"].map((f) => (
          <button
            key={f}
            className={filter === f ? "selected" : ""}
            onClick={() => set(f)}
          >
            {f}
          </button>
        ))}
        <IconBtn
          label="Rescan models"
          onClick={async () => {
            loading(true);
            try {
              await refresh();
              await sleep(450);
            } finally {
              loading(false);
            }
          }}
        >
          <RefreshCw size={16} className={busy ? "spin" : ""} />
        </IconBtn>
      </div>
      <p>
        Chat with Ollama models and supported MLX snapshots on Apple Silicon.
        Other files are listed for inspection.
      </p>
      <div className="library">
        {!models.length && <p>No models found in your local caches.</p>}
        {models
          .filter((m) => filter === "All" || m.source === filter)
          .map((m) => (
            <div className="modelRow" key={m.path} title={m.path}>
              <Box size={19} />
              <div>
                {m.name}
                <small>
                  {[m.source, m.format, m.quantization, gb(m.size_bytes)]
                    .filter(Boolean)
                    .join(" · ")}
                </small>
              </div>
              {m.chat ? (
                <button className="secondary" onClick={() => select(m.name)}>
                  Chat <ArrowRight size={14} />
                </button>
              ) : (
                <span
                  className={"tag " + (m.status !== "present" ? "warning" : "")}
                  title={m.detail || m.status}
                >
                  {m.status === "present" ? "Inventory only" : m.status}
                </span>
              )}
            </div>
          ))}
      </div>
    </>
  );
}
function Composer({
  mtpReady,
  mtpOn,
  toggleMtp,
  model,
  profile,
  choose,
  busy,
  stop,
  send,
  input,
  draft,
  change,
  notice,
}) {
  const [open, set] = useState(false),
    [file, attach] = useState(null);
  const upload = useRef();
  useEffect(() => {
    let t = input.current;
    t.style.height = "auto";
    t.style.height = Math.min(t.scrollHeight, 150) + "px";
  }, [draft]);
  async function add(f) {
    if (!f) return;
    if (f.size > 24000)
      return notice("Please choose a text file smaller than 24 KB.");
    const text = await f.text();
    if (!text.trim() || /[\x00\uFFFD]/.test(text))
      return notice("Please choose a nonempty UTF-8 text file.");
    attach({ name: f.name, text });
    input.current.focus();
  }
  function submit() {
    if (!draft.trim() || busy) return;
    if (!model)
      return notice("Add a local text model before sending a message.");
    const content = file
      ? draft.trim() + "\n\nAttached text (" + file.name + "):\n" + file.text
      : draft.trim();
    if (
      file &&
      content.length >
        {
          Auto: 10500,
          "Low memory": 3500,
          Balanced: 10500,
          "Long context": 22500,
        }[profile]
    )
      return notice("Shorten the attachment or select a larger context.");
    send({
      role: "user",
      content,
      display: draft.trim(),
      filename: file?.name,
    });
    attach(null);
    change("");
  }
  const ProfileIcon = profiles.find((p) => p[0] === profile)[2];
  return (
    <div className="inputFrame">
      <div className="composer">
        {file && (
          <div className="attachment">
            <File size={15} />
            {file.name}
            <IconBtn
              label="Remove attachment"
              icon={X}
              onClick={() => attach(null)}
            />
          </div>
        )}
        <textarea
          ref={input}
          rows="1"
          placeholder="Ask Larpy anything..."
          aria-label="Message Larpy"
          value={draft}
          onChange={(e) => change(e.target.value)}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="tools">
          <input
            type="file"
            hidden
            ref={upload}
            accept=".txt,.md,.py,.js,.ts,.json,.csv,.rs,.html,.css,.log,.yaml,.toml"
            onChange={(e) => {
              add(e.target.files[0]);
              e.target.value = "";
            }}
          />
          <IconBtn
            icon={Plus}
            label="Attach a text file"
            onClick={() => upload.current.click()}
          />
          <span className="divider" />
          <div className="anchor">
            <button
              className="profile"
              onClick={() => set(!open)}
              disabled={busy}
            >
              <ProfileIcon size={16} />
              {profile}
              <ChevronDown size={14} />
            </button>
            {open && (
              <Popover up onClose={() => set(false)}>
                <div className="eyebrow">Inference profile</div>
                {profiles.map(([name, hint, I]) => (
                  <button
                    className="option"
                    key={name}
                    onClick={() => {
                      choose(name);
                      set(false);
                    }}
                  >
                    <I size={17} />
                    <div>
                      {name}
                      <small>{hint}</small>
                    </div>
                    {name === profile && <Check size={16} />}
                  </button>
                ))}
              </Popover>
            )}
          </div>
          {mtpReady != null && (
            <button
              className="mtp"
              type="button"
              aria-pressed={mtpOn}
              disabled={busy}
              title={mtpReady
                ? "Experimental Metal decoding · drafts two tokens · recomputes chat history"
                : "Prediction head missing · click for setup"}
              onClick={() => mtpReady ? toggleMtp(!mtpOn) :
                notice(model.includes("-4B-")
                  ? "Run python3 scripts/fetch_qwen_mtp.py in Larpy, then rescan Models."
                  : `Run python3 scripts/fetch_small_mtp.py ${model.split("-").at(-3)} in Larpy, then rescan Models.`)}
            >
              <Zap size={14} fill={mtpOn ? "currentColor" : "none"} />
              Metal MTP{!mtpReady && " setup"}
            </button>
          )}
          <button
            className="send"
            aria-label={busy ? "Stop generation" : "Send message"}
            disabled={!busy && !draft.trim()}
            onClick={busy ? stop : submit}
          >
            {busy ? (
              <Square size={15} fill="white" />
            ) : (
              <ArrowUp size={21} strokeWidth={2.5} />
            )}
          </button>
        </div>
      </div>
    </div>
  );
}

function App() {
  const [data, setData] = useState(defaults),
    [loaded, load] = useState(false),
    [models, list] = useState([]),
    [hw, device] = useState({});
  const [panel, show] = useState(""),
    [side, toggle] = useState(innerWidth >= 890),
    [draft, change] = useState(""),
    [active, activate] = useState(null);
  const [task, work] = useState(""),
    [stage, progress] = useState({}),
    [query, search] = useState(""),
    [remove, confirm] = useState(null),
    [toast, notify] = useState("");
  const input = useRef(),
    scroll = useRef(),
    sticky = useRef(true),
    saveQueue = useRef(Promise.resolve()),
    busy = useRef(false),
    toastTimer = useRef();
  const patch = (part) => setData((old) => ({ ...old, ...part }));
  const { sessions, model, profile, metrics, motion, results } = data;
  const choices = models.filter((m) => m.chat);
  const mtpReady = choices.find((m) => m.name === model)?.mtp;
  const legacyMtp = model === "mlx-community/Qwen3.5-4B-MLX-4bit" && data.mtp === true;
  const mtpOn = mtpReady === true && (data.mtpByModel?.[model] ?? legacyMtp);
  const decoderSetting = (enabled) => ({
    mtpByModel: { ...data.mtpByModel, [model]: enabled },
  });
  const [compare, setCompare] = useState(false);
  const engines = mtpReady && compare;
  const resultKey = engines ? model + "/decoders" : model;
  const measuring = task === "bench" || task === "compare";
  const [editing, edit] = useState(null);
  const [name, setName] = useState("");
  function rename(s) {
    if (task) return;
    edit(s);
    setName(s.title);
    show("Rename chat");
  }
  const matches =
    panel === "Search chats"
      ? sessions.filter((s) => matchesChat(s, query))
      : [];
  const session = sessions.find((s) => s.id === active),
    items = session?.messages || [];
  function notice(text) {
    notify(text);
    clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => notify(""), 3700);
  }
  function refresh() {
    return api()
      .models()
      .then((ms) => {
        list(ms);
        if (!ms.some((m) => m.chat && m.name === model))
          patch({ model: ms.find((m) => m.chat)?.name || "" });
      })
      .catch((e) => notice(e.message));
  }
  useEffect(() => {
    async function init() {
      try {
        const r = await api().load();
        device(r.hardware);
        list(r.models);
        const d = { ...defaults, ...r.state };
        d.sessions = d.sessions.map((s) =>
          s.customTitle ? s : { ...s, title: autoTitle(s.messages) },
        );
        if (!r.models.some((m) => m.name === d.model && m.chat))
          d.model = r.models.find((m) => m.chat)?.name || "";
        setData(d);
        load(true);
      } catch (e) {
        notify("Could not open Larpy. " + e.message);
      }
    }
    if (window.pywebview?.api?.load) init();
    else window.addEventListener("pywebviewready", init, { once: true });
    const resize = () => {
      if (innerWidth < 890) toggle(false);
    };
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);
  useEffect(() => {
    if (!loaded || task) return;
    const t = setTimeout(() => {
      saveQueue.current = saveQueue.current
        .then(() => api().save(data))
        .catch(() => notice("Could not save chats on this device."));
    }, 100);
    return () => clearTimeout(t);
  }, [data, loaded, task]);
  useEffect(() => {
    if (active) input.current?.focus();
  }, [active]);
  useEffect(() => {
    if (scroll.current && sticky.current)
      scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [items, active]);
  function newChat() {
    if (panel && panel !== "Models") return;
    if (task) return notice("Stop the current run first.");
    activate(null);
    change("");
    show("");
    if (innerWidth < 890) toggle(false);
    requestAnimationFrame(() => input.current?.focus());
  }
  function openChat(s) {
    if (task) return;
    sticky.current = true;
    activate(s.id);
    show("");
    change("");
    if (innerWidth < 890) toggle(false);
    if (choices.some((m) => m.name === s.model)) patch({ model: s.model });
  }
  useEffect(() => {
    function keys(e) {
      if (panel || (!e.metaKey && !e.ctrlKey)) return;
      if (e.key === "n") {
        e.preventDefault();
        newChat();
      }
      if (e.key === "k" && !task) {
        e.preventDefault();
        search("");
        show("Search chats");
      }
      if (e.key === "b") {
        e.preventDefault();
        toggle((v) => !v);
      }
    }
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  });
  async function run(kind, messages, handle) {
    if (busy.current) return;
    busy.current = true;
    work(kind);
    progress({
      progress: isMLX(model) ? "Starting MLX…" : "Starting Ollama…",
      step: 0,
    });
    try {
      await api().start(kind, model, messages, profile, kind === "compare" || (kind === "chat" && mtpOn));
      while (true) {
        const events = await api().poll();
        for (const ev of events) {
          handle(ev);
          if (ev.done) return;
        }
        await sleep(26);
      }
    } catch (e) {
      handle({ done: true, error: e.message });
    } finally {
      work("");
      busy.current = false;
    }
  }
  function send(msg, redo = false) {
    if (busy.current) return;
    sticky.current = true;
    const key = active || id(),
      history = redo ? items.slice(0, -1) : [...items, msg];
    const title = session?.customTitle ? session.title : autoTitle(history);
    let answer = { role: "assistant", content: "", profile };
    function update() {
      const s = {
        id: key,
        title,
        customTitle: !!session?.customTitle,
        model,
        messages: [...history, answer],
      };
      setData((d) => ({
        ...d,
        sessions: [s, ...d.sessions.filter((x) => x.id !== key)],
      }));
    }
    activate(key);
    update();
    run(
      "chat",
      history
        .filter((x) => x.content && !x.error)
        .map(({ role, content }) => ({ role, content })),
      (ev) => {
        answer = {
          ...answer,
          content: answer.content + (ev.text || ""),
          stats: ev.stats,
          error: ev.error,
          stopped: ev.stopped,
        };
        update();
      },
    );
  }
  function benchmark() {
    const rows = [];
    run(engines ? "compare" : "bench", [], (ev) => {
      if (ev.progress) progress(ev);
      if (ev.measured) rows.push(ev);
      if (ev.error) notice(ev.error);
      if (ev.done && rows.length === 2 && !ev.stopped && !ev.error)
        patch({
          results: {
            ...results,
            [resultKey]: rows.map((r) => ({
              ...r,
              recommended: r.measured === ev.recommended,
            })),
          },
        });
    });
  }
  const stop = () => api().stop();
  const close = () => {
    if (measuring) return notice("Stop the benchmark before closing.");
    show("");
    confirm(null);
  };
  if (!loaded) return <div className="loader">{toast || <Cat talking />}</div>;
  return (
    <div
      className={"app " + (side ? "expanded " : "") + (motion ? "" : "still")}
    >
      {side && (
        <button
          className="scrim"
          onClick={() => toggle(false)}
          aria-label="Hide sidebar"
        />
      )}
      <aside inert={!side}>
        <div className="sideInner">
          <div className="brand">
            <Cat small />
            larpy
            <IconBtn
              icon={PanelLeft}
              label="Collapse sidebar"
              onClick={() => toggle(false)}
            />
          </div>
          <nav>
            <button className="new" onClick={newChat}>
              <SquarePen />
              New chat<kbd aria-hidden="true">{cmdKey} N</kbd>
            </button>
            {[
              [Search, "Search chats", cmdKey + " K"],
              [Boxes, "Models"],
              [ChartNoAxesCombined, "Benchmarks"],
            ].map(([I, text, key]) => (
              <button
                key={text}
                disabled={!!task}
                onClick={() => {
                  search("");
                  show(text);
                }}
              >
                <I />
                {text}
                {key && <kbd aria-hidden="true">{key}</kbd>}
              </button>
            ))}
          </nav>
          <div className="recents">
            <div className="eyebrow">Recent chats</div>
            {!sessions.length && <div className="empty">No chats yet</div>}
            {sessions.map((s) => (
              <div
                key={s.id}
                className={"recent " + (active === s.id ? "active" : "")}
              >
                <button
                  title={s.title}
                  disabled={!!task}
                  onClick={() => openChat(s)}
                >
                  {s.title}
                </button>
                <IconBtn
                  icon={PenLine}
                  label="Rename chat"
                  disabled={!!task}
                  onClick={() => rename(s)}
                />
                <IconBtn
                  icon={Trash2}
                  label="Delete chat"
                  disabled={!!task}
                  onClick={() => {
                    confirm(s);
                    show("Delete chat?");
                  }}
                />
              </div>
            ))}
          </div>
          <div className="bottom">
            <div className="chip">
              <Cpu size={19} />
            </div>
            <div>
              {hw.chip}
              <small>{hw.memory}</small>
            </div>
            <IconBtn
              icon={Settings}
              label="Settings"
              onClick={() => show("Settings")}
            />
          </div>
        </div>
      </aside>
      <main>
        <header className="top">
          {!side && (
            <IconBtn
              icon={PanelLeft}
              label="Open sidebar"
              onClick={() => toggle(true)}
            />
          )}
          <Selector
            models={choices}
            model={model}
            select={(model) => patch({ model })}
            disabled={!!task}
          />
          <div className="local">
            <i />
            On device
          </div>
          <span className="divider" />
          <IconBtn
            icon={SlidersHorizontal}
            label="Chat settings"
            onClick={() => show("Settings")}
          />
        </header>
        <div className={"workspace " + (!items.length ? "welcome" : "")}>
          {!items.length ? (
            <div className="intro">
              <button
                className="mascot"
                aria-label="Say hello to Larpy"
                onClick={(e) => {
                  const b = e.currentTarget;
                  b.classList.remove("hello");
                  void b.offsetWidth;
                  b.classList.add("hello");
                  input.current.focus();
                }}
              >
                <Cat />
              </button>
              <h1>What’s on your mind?</h1>
            </div>
          ) : (
            <div
              className="conversation"
              ref={scroll}
              onScroll={(e) => {
                let el = e.currentTarget;
                sticky.current =
                  el.scrollHeight - el.scrollTop - el.clientHeight < 90;
              }}
            >
              <div className="column">
                {items.map((m, i) => (
                  <Message
                    key={active + "-" + i}
                    item={m}
                    metrics={metrics}
                    streaming={i === items.length - 1 && task === "chat"}
                    retry={
                      i === items.length - 1 && !task
                        ? () => send(null, true)
                        : null
                    }
                  />
                ))}
              </div>
            </div>
          )}
          <div className="column composeCol">
            <Composer
              mtpReady={mtpReady}
              mtpOn={mtpOn}
              toggleMtp={(mtp) => {
                patch(decoderSetting(mtp));
                notice(mtp ? "Metal MTP on · chat history will be recomputed" : "Standard MLX on");
              }}
              key={active || "new"}
              model={model}
              profile={profile}
              choose={(profile) => patch({ profile })}
              busy={task === "chat"}
              stop={stop}
              send={send}
              input={input}
              draft={draft}
              change={change}
              notice={notice}
            />
            {!items.length && (
              <div className="suggest">
                {suggestions.map(([I, text, prompt]) => (
                  <button
                    key={text}
                    onClick={() => {
                      change(prompt);
                      input.current.focus();
                    }}
                  >
                    <I size={16} />
                    {text}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
        <footer>
          <LockKeyhole size={12} />
          Chats stay on this device
        </footer>
      </main>
      {panel && (
        <Modal title={panel} close={close}>
          {panel === "Models" && (
            <Library
              models={models}
              refresh={refresh}
              select={(model) => {
                patch({ model });
                newChat();
              }}
            />
          )}
          {panel === "Search chats" && (
            <>
              <input
                className="search"
                placeholder="Search messages and titles"
                value={query}
                onChange={(e) => search(e.target.value)}
              />
              {matches.map((s) => (
                <button
                  className="option"
                  key={s.id}
                  onClick={() => openChat(s)}
                >
                  <MessageSquare size={16} />
                  {s.title}
                </button>
              ))}
              {!matches.length && (
                <p>
                  {query
                    ? "No matching chats."
                    : "Your chats will appear here."}
                </p>
              )}
            </>
          )}
          {panel === "Rename chat" && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!name.trim()) return;
                patch({
                  sessions: sessions.map((s) =>
                    s.id === editing.id
                      ? { ...s, title: name.trim(), customTitle: true }
                      : s,
                  ),
                });
                close();
              }}
            >
              <input
                className="search"
                aria-label="Chat title"
                value={name}
                maxLength={90}
                onFocus={(e) => e.target.select()}
                onChange={(e) => setName(e.target.value)}
              />
              <div className="actions">
                <button
                  className="secondary"
                  type="button"
                  onClick={() => {
                    patch({
                      sessions: sessions.map((s) =>
                        s.id === editing.id
                          ? {
                              ...s,
                              title: autoTitle(s.messages),
                              customTitle: false,
                            }
                          : s,
                      ),
                    });
                    close();
                  }}
                >
                  Use automatic title
                </button>
                <button type="button" className="secondary" onClick={close}>
                  Cancel
                </button>
                <button className="primary" disabled={!name.trim()}>
                  Save
                </button>
              </div>
            </form>
          )}
          {panel === "Delete chat?" && (
            <>
              <p>This removes “{remove.title}” from this device.</p>
              <div className="actions">
                <button className="secondary" onClick={close}>
                  Cancel
                </button>
                <button
                  className="primary"
                  onClick={() => {
                    patch({
                      sessions: sessions.filter((s) => s.id !== remove.id),
                    });
                    if (active === remove.id) {
                      activate(null);
                      change("");
                    }
                    close();
                  }}
                >
                  Delete
                </button>
              </div>
            </>
          )}
          {panel === "Settings" && (
            <>
              {[
                [
                  metrics,
                  "metrics",
                  "Response metrics",
                  "Show speed, token count and latency.",
                ],
                [
                  motion,
                  "motion",
                  "Animations",
                  "Playful motion and panel transitions.",
                ],
              ].map(([v, k, label, hint]) => (
                <div key={k} className="setting">
                  <div>
                    {label}
                    <small>{hint}</small>
                  </div>
                  <button
                    role="switch"
                    aria-label={label}
                    aria-checked={v}
                    onClick={() => patch({ [k]: !v })}
                  >
                    <i />
                  </button>
                </div>
              ))}
              <p>
                Larpy saves chat history and attached text in a local file on
                this device. Messages go to Ollama or MLX on this computer.
              </p>
              <p>
                Larpy 0.2.0 · {hw.chip} · {hw.memory}
              </p>
            </>
          )}
          {panel === "Benchmarks" && (
            <>
              <Selector
                models={choices}
                model={model}
                select={(model) => patch({ model })}
                disabled={!!task}
              />
              {mtpReady && (
                <div className="decoderTabs">
                  <button disabled={!!task} aria-pressed={!engines} onClick={() => setCompare(false)}>Profiles</button>
                  <button disabled={!!task} aria-pressed={!!engines} onClick={() => setCompare(true)}>MLX vs Metal MTP</button>
                </div>
              )}
              {engines ? (
                <p>Compare two warmed decoders on one explanation and two coding prompts
                  using Balanced, up to 128 tokens each. Rates include prompt time.
                  This test leaves Auto unchanged.</p>
              ) : <p>
                Compare Balanced and Low memory on the same three prompts. Each
                profile gets a warm-up, then up to 64 tokens per prompt. Results
                show medians and{" "}
                {isMLX(model) ? "peak MLX memory" : "Ollama’s model allocation"}
                . Running this test updates Auto for this model. Manual profiles
                stay selected.
                {mtpReady != null && " This profile test uses standard MLX."}
              </p>}
              {measuring ? (
                <div className="running">
                  <LoaderCircle size={17} className="spin" />
                  {stage.progress}
                  <progress value={stage.step + 0.25} max="8" />
                </div>
              ) : (
                results[resultKey]?.map((r) => (
                  <div className="result" key={r.measured}>
                    <strong>
                      {r.measured}{" "}
                      {r.recommended && (
                        <span
                          className="tag autoChoice"
                          title="Auto uses this profile for short chats and Balanced for longer ones"
                        >
                          Auto pick
                        </span>
                      )}
                    </strong>
                    <b>{r.tps} tok/s</b>
                    <small>
                      {r.first}s to first token
                      {r.size
                        ? " · " +
                          gb(r.size) +
                          (isMLX(model) ? " peak" : " allocated")
                        : ""}
                    </small>
                    <div className="bar">
                      <i
                        style={{
                          width:
                            (100 * r.tps) /
                              Math.max(...results[resultKey].map((x) => x.tps)) +
                            "%",
                        }}
                      />
                    </div>
                    <button
                      className="secondary"
                      onClick={() => {
                        patch(engines ? decoderSetting(r.measured === "Metal MTP") : { profile: r.measured });
                        close();
                        notice(r.measured + (engines ? " enabled" : " profile applied"));
                      }}
                    >
                      {engines ? "Use decoder" : "Use profile"}
                    </button>
                  </div>
                ))
              )}
              <div className="actions">
                {measuring ? (
                  <button className="secondary" onClick={stop}>
                    Stop benchmark
                  </button>
                ) : (
                  <>
                    {results[resultKey]?.some((r) => r.recommended) &&
                      profile !== "Auto" && (
                        <button
                          className="secondary"
                          onClick={() => {
                            patch({ profile: "Auto" });
                            close();
                            notice("Auto enabled");
                          }}
                        >
                          Use Auto
                        </button>
                      )}
                    <button
                      disabled={!model}
                      className="primary"
                      onClick={benchmark}
                    >
                      {results[resultKey] ? "Run again" : "Run benchmark"}
                    </button>
                  </>
                )}
              </div>
            </>
          )}
          {toast && <p role="alert">{toast}</p>}
        </Modal>
      )}
      {toast && !panel && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
