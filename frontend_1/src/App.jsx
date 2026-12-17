import React, { useEffect, useMemo, useRef, useState } from "react";
import "./styles.css";
import "./chat-history.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000/api";
const QUICK_QUESTIONS = [
  ["calendar", "Important dates", "What are the important dates for this tender?"],
  ["file", "Document Specification", "What are the document specifications for this tender?"],
  ["rupee", "EMD amount", "What is the EMD amount?"],
  ["calendar", "Bid closing date", "What is the bid closing date?"],
  ["chart", "Minimum turnover", "What is the minimum turnover?"],
  ["list", "Documents required", "What documents are required?"],
  ["target", "Eligibility", "What are the eligibility requirements?"],
  ["briefcase", "Past experience", "What is the past experience requirement?"],

  ["check", "Bid to RA enabled", "Is bid to RA enabled for this tender?"],
  ["shield", "EMD exemption", "Is EMD exemption applicable to this tender?"],
  ["calendarCheck", "Start date", "What is the start date of this tender?"],
  ["rupee", "Payment terms", "What are the payment terms?"],
  ["calendar", "Pre-bid meeting", "Is there a pre-bid meeting for this tender?"],
];

// Fields shown in the automatic tender summary (answers come from /tender-summary).
const SUMMARY_LABELS = [
  ["start_date", "Start date"],
  ["end_date", "End date"],
  ["opening_date", "Opening date"],
  ["bid_to_ra", "Bid to RA enabled"],
  ["emd_exemption", "EMD exemption"],
  ["payment_terms", "Payment terms"],
  ["pre_bid", "Pre-bid meeting"],
];

/* ---------- UI-only helpers (no application logic) ---------- */
const CAL = "M5 4h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z";
const ICONS = {
  plus: ["M12 5v14", "M5 12h14"],
  mail: ["M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z", "m22 7-10 6L2 7"],
  bell: ["M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9", "M10.3 21a1.94 1.94 0 0 0 3.4 0"],
  chevronDown: ["m6 9 6 6 6-6"],
  chevronRight: ["m9 18 6-6-6-6"],
  upload: ["M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4", "M17 8l-5-5-5 5", "M12 3v12"],
  file: ["M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z", "M14 2v6h6", "M16 13H8", "M16 17H8", "M10 9H8"],
  arrowUp: ["M12 19V5", "m5 12 7-7 7 7"],
  arrowUpRight: ["M7 17 17 7", "M7 7h10v10"],
  trash: ["M3 6h18", "M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6", "M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"],
  logout: ["M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4", "m16 17 5-5-5-5", "M21 12H9"],
  menu: ["M4 6h16", "M4 12h16", "M4 18h16"],
  x: ["M18 6 6 18", "M6 6l12 12"],
  tick: ["M20 6 9 17l-5-5"],
  copy: ["M11 9h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2v-9a2 2 0 0 1 2-2z", "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"],
  sparkles: ["M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z", "M19 16v4", "M17 18h4"],
  landmark: ["M3 22h18", "M6 18v-7", "M10 18v-7", "M14 18v-7", "M18 18v-7", "M12 2 20 7H4z"],
  history: ["M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z", "M12 6v6l4 2"],
  rupee: ["M6 3h12", "M6 8h12", "m6 13 8.5 8", "M6 13h3", "M9 13c6.667 0 6.667-10 0-10"],
  calendar: [CAL, "M16 2v4", "M8 2v4", "M3 10h18"],
  calendarCheck: [CAL, "M16 2v4", "M8 2v4", "M3 10h18", "m9 16 2 2 4-4"],
  chart: ["M12 20V10", "M18 20V4", "M6 20v-4"],
  list: ["M11 6h10", "M11 12h10", "M11 18h10", "m3 6 1.5 1.5L7 5", "m3 12 1.5 1.5L7 11", "m3 18 1.5 1.5L7 17"],
  target: ["M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z", "M12 6a6 6 0 1 0 0 12 6 6 0 0 0 0-12z", "M12 10a2 2 0 1 0 0 4 2 2 0 0 0 0-4z"],
  briefcase: ["M4 7h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2z", "M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"],
  check: ["M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z", "m9 12 2 2 4-4"],
  shield: ["M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z", "m9 12 2 2 4-4"],
};

function Icon({ name, size = 18 }) {
  return (
    <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {(ICONS[name] || []).map((d, i) => <path key={i} d={d} />)}
    </svg>
  );
}

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch { /* clipboard unavailable – ignore */ }
  }
  return (
    <button type="button" className="msg-action" onClick={copy} aria-label="Copy answer">
      <Icon name={copied ? "tick" : "copy"} size={14} />
      {copied ? "Copied" : "Copy"}
    </button>
  );
}

async function request(path, { token, ...options } = {}) {
  const headers = { ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }), ...(token ? { Authorization: `Bearer ${token}` } : {}), ...options.headers };
  const response = await fetch(`${API}${path}`, { ...options, headers });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || data.message || "Something went wrong.");
  return data;
}


// Renders **bold** parts of an answer line.
function renderBold(line) {
  return line.split(/(\*\*[^*]+\*\*)/g).filter(Boolean).map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : part
  );
}

// Splits a summary answer into separate lines (bullets start a new line).
function summaryLines(text) {
  return String(text || "")
    .replace(/\s+\*\s+(?=\*\*)/g, "\n")
    .split("\n")
    .map((l) => l.trim().replace(/^[*\-•]\s+/, ""))
    .filter(Boolean);
}

function Brand() {
  return (
    <div className="brand">
      <img className="brand-company-logo" src="/guardinger-logo.png" alt="Guardinger Advanced Technologies" />
      <div className="brand-product">
        <div className="brand-title">TenderIQ</div>
        <div className="brand-subtitle">Tender document intelligence</div>
      </div>
    </div>
  );
}

function AuthPage({ onLogin }) {
  const [tab, setTab] = useState("login");
  const [form, setForm] = useState({ name: "", email: "", password: "", confirm: "" });
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));

  async function submit(e) {
    e.preventDefault(); setNotice(null);
    if (tab === "signup") {
      if (!form.name.trim() || !form.email.trim() || !form.password || !form.confirm) return setNotice({ type: "error", text: "Please fill all fields." });
      if (!form.email.includes("@")) return setNotice({ type: "error", text: "Please enter a valid email address." });
      if (form.password.length < 6) return setNotice({ type: "error", text: "Password must contain at least 6 characters." });
      if (form.password !== form.confirm) return setNotice({ type: "error", text: "Passwords do not match." });
    } else if (!form.email || !form.password) return setNotice({ type: "error", text: "Please enter both email and password." });
    setBusy(true);
    try {
      if (tab === "signup") {
        const data = await request("/auth/signup", { method: "POST", body: JSON.stringify({ name: form.name, email: form.email, password: form.password }) });
        setNotice({ type: "success", text: (data.message || "Account created successfully.") + " You can now log in." });
        setTab("login"); setForm((f) => ({ ...f, password: "", confirm: "" }));
      } else {
        const data = await request("/auth/login", { method: "POST", body: JSON.stringify({ email: form.email, password: form.password }) });
        onLogin(data);
      }
    } catch (err) { setNotice({ type: "error", text: err.message }); } finally { setBusy(false); }
  }

  return (
    <main className="auth-page">
      <section className="auth-form-side">
        <div className="auth-company-lockup">
          <img
            src="/guardinger-logo.png"
            alt="Guardinger Advanced Technologies"
            className="auth-company-logo"
          />
          <span className="company-caption">GUARDINGER TECHNOLOGY</span>
        </div>

        <div className="auth-card">
          <div className="auth-intro">
            <span className="auth-kicker">TENDERIQ WORKSPACE</span>
            <h2>{tab === "login" ? "Welcome back" : "Create your account"}</h2>
            <p>
              {tab === "login"
                ? "Sign in to continue to your tender workspace."
                : "Create an account to start analyzing tenders."}
            </p>
          </div>

          <form onSubmit={submit}>
            {tab === "signup" && (
              <label>
                Full name
                <input
                  value={form.name}
                  onChange={set("name")}
                  placeholder="Enter your full name"
                  autoComplete="name"
                />
              </label>
            )}

            <label>
              Email address
              <input
                type="email"
                value={form.email}
                onChange={set("email")}
                placeholder="you@company.com"
                autoComplete="email"
              />
            </label>

            <label>
              Password
              <div className="password-wrap">
                <input
                  type={showPassword ? "text" : "password"}
                  value={form.password}
                  onChange={set("password")}
                  placeholder={tab === "login" ? "Enter your password" : "Create a password (6+ characters)"}
                  autoComplete={tab === "login" ? "current-password" : "new-password"}
                />
                <button
                  type="button"
                  className="password-toggle"
                  onClick={() => setShowPassword((v) => !v)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? "Hide" : "Show"}
                </button>
              </div>
            </label>

            {tab === "signup" && (
              <label>
                Confirm password
                <div className="password-wrap">
                  <input
                    type={showConfirm ? "text" : "password"}
                    value={form.confirm}
                    onChange={set("confirm")}
                    placeholder="Re-enter your password"
                    autoComplete="new-password"
                  />
                  <button
                    type="button"
                    className="password-toggle"
                    onClick={() => setShowConfirm((v) => !v)}
                    aria-label={showConfirm ? "Hide confirmation password" : "Show confirmation password"}
                  >
                    {showConfirm ? "Hide" : "Show"}
                  </button>
                </div>
              </label>
            )}

            {notice && <div className={`notice ${notice.type}`} role="status">{notice.text}</div>}

            <button className="primary full auth-submit" disabled={busy}>
              {busy ? "Please wait…" : tab === "login" ? "Sign in to TenderIQ  →" : "Create account  →"}
            </button>
          </form>

          <div className="auth-switch">
            {tab === "login" ? (
              <>
                <span>New user?</span>{" "}
                <button
                  type="button"
                  onClick={() => { setTab("signup"); setNotice(null); }}
                >
                  Create an account
                </button>
              </>
            ) : (
              <>
                <span>Already have an account?</span>{" "}
                <button
                  type="button"
                  onClick={() => { setTab("login"); setNotice(null); }}
                >
                  Sign in
                </button>
              </>
            )}
          </div>

          <p className="auth-security-note"><span>▣</span> Secure access to your tender workspace</p>
        </div>

        <footer className="auth-bottom">
          © {new Date().getFullYear()} Guardinger Technology Pvt. Ltd. <span>•</span> TenderIQ
        </footer>
      </section>
    </main>
  );
}


export default function App() {
  const [session, setSession] = useState(() => {
    try { return JSON.parse(localStorage.getItem("tenderiq-session") || "null"); } catch { return null; }
  });
  const [tenders, setTenders] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [messages, setMessages] = useState([]);
  const [chatHistory, setChatHistory] = useState([]);
  const [activeChatId, setActiveChatId] = useState(null);
  const [historyBusy, setHistoryBusy] = useState(false);
  const [question, setQuestion] = useState("");
  const [notifications, setNotifications] = useState([]);
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [showTenderList, setShowTenderList] = useState(false);
  const [showNotifications, setShowNotifications] = useState(false);

  const [showQuickQuestions, setShowQuickQuestions] = useState(true);
  const [summary, setSummary] = useState({});
  const [showChatHistory, setShowChatHistory] = useState(true);

  // Extra e-mail recipients for bid-closing reminders
  const [recipients, setRecipients] = useState([]);
  const [recipientName, setRecipientName] = useState("");
  const [recipientEmail, setRecipientEmail] = useState("");
  const [recipientBusy, setRecipientBusy] = useState(false);
  const [showRecipients, setShowRecipients] = useState(true);

  const endRef = useRef(null);
  // UI-only state: mobile sidebar drawer + auto-growing message box
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [tenderFilter, setTenderFilter] = useState("");
  useEffect(() => {
    const onKey = (e) => {
      if (e.key !== "Escape") return;
      setShowTenderList(false); setShowNotifications(false); setSidebarOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const textareaRef = useRef(null);
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [question]);
  const selected = useMemo(() => tenders.find((t) => t.tender_id === selectedId), [tenders, selectedId]);
  const unread = notifications.filter((n) => !n.is_read).length;

  useEffect(() => { if (session?.token) localStorage.setItem("tenderiq-session", JSON.stringify(session)); else localStorage.removeItem("tenderiq-session"); }, [session]);
  useEffect(() => { if (!session?.token) return; (async () => { try { await request("/me", { token: session.token }); await Promise.all([loadTenders(), loadNotifications(), loadChatHistory(), loadRecipients()]); } catch { setSession(null); } })(); }, [session?.token]);
  // Automatically fetch the summary whenever a tender is selected.
  // Fields are requested one by one so each line appears as soon as it is ready.
  useEffect(() => {
    setSummary({});
    if (!session?.token || !selectedId) return;
    let cancelled = false;
    (async () => {
      for (const [key] of SUMMARY_LABELS) {
        if (cancelled) return;
        try {
          const data = await request(`/tender-summary?tender_id=${encodeURIComponent(selectedId)}&field=${key}`, { token: session.token });
          if (!cancelled) setSummary((prev) => ({ ...prev, [key]: { status: "ok", answer: data.answer } }));
        } catch {
          if (!cancelled) setSummary((prev) => ({ ...prev, [key]: { status: "error" } }));
        }
      }
    })();
    return () => { cancelled = true; };
  }, [selectedId, session?.token]);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);
  async function loadTenders() {
    const data = await request("/tenders", { token: session.token }); setTenders(data.tenders || []);
    setSelectedId((current) => current && data.tenders.some((t) => t.tender_id === current) ? current : data.tenders[0]?.tender_id || "");
  }
  async function loadNotifications() { const data = await request("/notifications", { token: session.token }); setNotifications(data.notifications || []); }
  async function loadChatHistory() {
    const data = await request("/chat-history", { token: session.token });
    setChatHistory(data.chats || []);
  }
  async function loadRecipients() {
    const data = await request("/recipients", { token: session.token });
    setRecipients(data.recipients || []);
  }
  async function addRecipient(e) {
    e.preventDefault();
    const email = recipientEmail.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) { setSuccess(""); setError("Please enter a valid email address."); return; }
    setRecipientBusy(true); setError(""); setSuccess("");
    try {
      const data = await request("/recipients", { token: session.token, method: "POST", body: JSON.stringify({ name: recipientName.trim(), email }) });
      setRecipients((items) => [data.recipient, ...items]);
      setRecipientName(""); setRecipientEmail("");
      setSuccess(`${data.recipient.email} will now receive bid closing reminders.`);
    } catch (err) { setError(err.message); }
    finally { setRecipientBusy(false); }
  }
  async function removeRecipient(id) {
    try {
      await request(`/recipients/${id}`, { token: session.token, method: "DELETE" });
      setRecipients((items) => items.filter((item) => item.id !== id));
    } catch (err) { setError(err.message); }
  }
  function newChat() {
    setActiveChatId(null); setMessages([]); setError(""); setSuccess("");
  }
  async function openChat(chatId) {
    if (busy || historyBusy) return;
    setHistoryBusy(true); setError(""); setSuccess("");
    try {
      const data = await request(`/chat-history/${chatId}`, { token: session.token });
      setActiveChatId(data.chat.id);
      setMessages((data.messages || []).map(({ role, content }) => ({ role, content })));
      setSelectedId(data.chat.tender_id && tenders.some((t) => t.tender_id === data.chat.tender_id) ? data.chat.tender_id : "");
    } catch (err) { setError(err.message); }
    finally { setHistoryBusy(false); }
  }
  async function deleteChat(chatId) {
    if (busy) return;
    try {
      await request(`/chat-history/${chatId}`, { token: session.token, method: "DELETE" });
      setChatHistory((items) => items.filter((item) => item.id !== chatId));
      if (activeChatId === chatId) newChat();
    } catch (err) { setError(err.message); }
  }
  function chooseTender(id) { if (id !== selectedId) { setSelectedId(id); newChat(); } setShowTenderList(false); }
  async function ask(raw) {
    const text = raw.trim();
    if (!text || busy) return;

    // Send only previous turns. The current question is sent separately.
    // This is temporary, in-memory conversation context, not permanent storage.
    const conversationHistory = messages
      .filter((m) => (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
      .slice(-50)
      .map((m) => ({ role: m.role, content: m.content.slice(0, 5000) }));

    setQuestion(""); setError(""); setSuccess("");
    setMessages((m) => [...m, { role: "user", content: text }]);
    setBusy(true);
    try {
      const data = await request("/chat", {
        token: session.token,
        method: "POST",
        body: JSON.stringify({
          question: text,
          tender_id: selectedId || null,
          chat_id: activeChatId,
          conversation_history: conversationHistory,
        }),
      });
      setActiveChatId(data.chat_id);
      setMessages((m) => [...m, { role: "assistant", content: data.answer }]);
      await loadChatHistory();
    } catch (err) {
      console.error("Tender chat request failed:", err);
      setMessages((m) => [...m, { role: "assistant", content: "The information is not available in the retrieved tender documents." }]);
    } finally { setBusy(false); }
  }
  async function upload() {
    if (!file) return;
    setError(""); setSuccess(""); setUploading(true);
    const body = new FormData(); body.append("file", file);
    try { const data = await request("/tenders/upload", { token: session.token, method: "POST", body }); setTenders(data.tenders || []); if (data.records?.[0]?.tender_id) { setSelectedId(data.records[0].tender_id); newChat(); } setSuccess(data.message); setFile(null); const input = document.getElementById("pdf-upload"); if (input) input.value = ""; await loadNotifications(); }
    catch (err) { setError(err.message); }
    finally { setUploading(false); }
  }
  async function markRead() { try { await request("/notifications/read-all", { token: session.token, method: "POST" }); await loadNotifications(); } catch (err) { setError(err.message); } }
  async function logout() { try { await request("/auth/logout", { token: session.token, method: "POST" }); } catch {} setSession(null); setMessages([]); setChatHistory([]); setActiveChatId(null); setTenders([]); setNotifications([]); setRecipients([]); }
  if (!session?.token) return <AuthPage onLogin={setSession} />;

  const hasMessages = messages.length > 0;
  const filterText = tenderFilter.trim().toLowerCase();
  const visibleTenders = filterText
    ? tenders.filter((t) => `${t.name} ${t.tender_id} ${t.ministry || ""}`.toLowerCase().includes(filterText))
    : tenders;
  const scopeLabel = selected ? selected.tender_id : "General questions";

  return <div className="app-shell">
    {sidebarOpen && <div className="scrim" onClick={() => setSidebarOpen(false)} />}
    {(showTenderList || showNotifications) && <div className="popover-backdrop" onClick={() => { setShowTenderList(false); setShowNotifications(false); }} />}

    {/* ───────── Sidebar ───────── */}
    <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
      <div className="sidebar-head">
        <Brand />
        <button type="button" className="icon-btn sidebar-close" onClick={() => setSidebarOpen(false)} aria-label="Close menu"><Icon name="x" /></button>
      </div>

      <button className="new-chat" onClick={() => { newChat(); setSidebarOpen(false); }}><Icon name="plus" size={16} /> New chat</button>

      <div className="sidebar-scroll">
        <section className="side-section chat-history-section">
          <button
            type="button"
            className="side-heading"
            onClick={() => setShowChatHistory((prev) => !prev)}
            aria-expanded={showChatHistory}
            aria-label={showChatHistory ? "Collapse Chat History" : "Expand Chat History"}
          >
            <Icon name="history" size={15} />
            <span>Chat history</span>
            <span className="chevron"><Icon name={showChatHistory ? "chevronDown" : "chevronRight"} size={15} /></span>
          </button>

          {showChatHistory && (
            chatHistory.length === 0 ? (
              <p className="side-empty">Your saved chats will appear here.</p>
            ) : (
              <div className="chat-history-list">
                {chatHistory.map((chat) => {
                  // Prefer the selected tender's name over the first question saved as chat.title.
                  // This works for existing chat-history records without changing the database schema.
                  const historyTender = tenders.find((t) => t.tender_id === chat.tender_id);
                  const historyTitle = historyTender?.name || chat.title || "New chat";
                  return (
                  <div className={`history-item ${activeChatId === chat.id ? "active" : ""}`} key={chat.id}>
                    <button
                      className="history-open"
                      title={`${historyTitle}${chat.tender_id ? ` (${chat.tender_id})` : ""}`}
                      onClick={() => { openChat(chat.id); setSidebarOpen(false); }}
                      disabled={historyBusy}
                    >
                      <span className="history-title">{historyTitle}</span>
                      {chat.tender_id && <span className="history-meta">{chat.tender_id}</span>}
                    </button>
                    <button className="history-delete" title="Delete chat" aria-label={`Delete ${chat.title}`} onClick={() => deleteChat(chat.id)}>
                      <Icon name="trash" size={15} />
                    </button>
                  </div>
                  );
                })}
              </div>
            )
          )}
        </section>

        <section className="side-section upload-section">
          <div className="side-heading static"><Icon name="file" size={15} /><span>Add a tender</span></div>
          <label className={`file-drop ${file ? "has-file" : ""}`} htmlFor="pdf-upload">
            <span className="file-symbol"><Icon name={file ? "file" : "upload"} size={17} /></span>
            <span className="file-text">
              <span className="file-name">{file ? file.name : "Choose a tender PDF"}</span>
              <small>{file ? "Ready to add" : "PDF files only"}</small>
            </span>
          </label>
          <input id="pdf-upload" type="file" accept="application/pdf,.pdf" onChange={(e) => setFile(e.target.files?.[0] || null)} hidden />
          <button className="upload-btn" disabled={!file || uploading} onClick={upload}>{uploading ? "Processing tender…" : <><Icon name="plus" size={15} /> Add PDF</>}</button>
          {uploading && <div className="progress-note">Extracting and indexing your tender document. This may take a few minutes.</div>}
        </section>

        <section className="side-section recipients-section">
          <button
            type="button"
            className="side-heading"
            onClick={() => setShowRecipients((prev) => !prev)}
            aria-expanded={showRecipients}
            aria-label={showRecipients ? "Collapse Add recipients" : "Expand Add recipients"}
          >
            <Icon name="mail" size={15} />
            <span>Add recipients</span>
            <span className="chevron"><Icon name={showRecipients ? "chevronDown" : "chevronRight"} size={15} /></span>
          </button>

          {showRecipients && (
            <>
              <form className="recipient-form" onSubmit={addRecipient}>
                <input
                  className="recipient-input"
                  value={recipientName}
                  onChange={(e) => setRecipientName(e.target.value)}
                  placeholder="Name (optional)"
                  maxLength={120}
                  aria-label="Recipient name"
                />
                <input
                  className="recipient-input"
                  type="email"
                  value={recipientEmail}
                  onChange={(e) => setRecipientEmail(e.target.value)}
                  placeholder="recipient@company.com"
                  aria-label="Recipient email address"
                />
                <button className="upload-btn" disabled={!recipientEmail.trim() || recipientBusy}>
                  {recipientBusy ? "Adding…" : <><Icon name="plus" size={15} /> Add recipient</>}
                </button>
              </form>
              <p className="recipient-note">They will receive bid closing reminder emails along with registered users.</p>

              {recipients.length === 0 ? (
                <p className="side-empty">No extra recipients added yet.</p>
              ) : (
                <div className="recipient-list">
                  {recipients.map((r) => (
                    <div className="recipient-item" key={r.id}>
                      <span className="recipient-text" title={r.email}>
                        {r.name && <strong>{r.name}</strong>}
                        <small>{r.email}</small>
                      </span>
                      <button type="button" className="recipient-delete" title="Remove recipient" aria-label={`Remove ${r.email}`} onClick={() => removeRecipient(r.id)}>
                        <Icon name="trash" size={15} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </section>
      </div>

      <div className="account">
        <div className="avatar">{(session.user?.name || "U").charAt(0).toUpperCase()}</div>
        <div className="account-text"><strong>{session.user?.name}</strong><span>{session.user?.email}</span></div>
        <button className="icon-btn logout-button" onClick={logout} title="Log out" aria-label="Log out"><Icon name="logout" size={17} /></button>
      </div>
    </aside>

    {/* ───────── Workspace ───────── */}
    <main className="main-panel">
      <header className="topbar">
        <button type="button" className="icon-btn menu-btn" onClick={() => setSidebarOpen(true)} aria-label="Open menu"><Icon name="menu" size={20} /></button>

        <div className="tender-switch-wrap">
          <button type="button" className="tender-switch" onClick={() => { setShowNotifications(false); setTenderFilter(""); setShowTenderList((v) => !v); }} aria-expanded={showTenderList} aria-haspopup="listbox" title="Select tender">
            <span className="tender-switch-icon"><Icon name="file" size={18} /></span>
            <span className="tender-switch-text">
              <span className="tender-switch-label">Select tender</span>
              {selected ? (
                <span className="tender-switch-line">
                  <strong>{selected.name}</strong>
                  <code>{selected.tender_id}</code>
                </span>
              ) : (
                <span className="tender-switch-line"><strong>{tenders.length ? "Choose a tender" : "No tenders yet"}</strong></span>
              )}
            </span>
            <span className="chevron"><Icon name="chevronDown" size={16} /></span>
          </button>

          {showTenderList && (
            <div className="popover tender-options" role="listbox">
              <div className="popover-title"><span>Select tender</span><span className="popover-count">{tenders.length} available</span></div>
              {tenders.length > 5 && (
                <input
                  className="tender-search"
                  type="search"
                  value={tenderFilter}
                  onChange={(e) => setTenderFilter(e.target.value)}
                  placeholder="Search by name, ID or ministry"
                  aria-label="Search tenders"
                  autoFocus
                />
              )}
              {tenders.length === 0 && <p className="side-empty dark-text">No tenders yet. Add a PDF from the sidebar.</p>}
              {tenders.length > 0 && visibleTenders.length === 0 && <p className="side-empty dark-text">No tenders match “{tenderFilter.trim()}”.</p>}
              {visibleTenders.map((t) => (
                <button key={t.tender_id} role="option" aria-selected={t.tender_id === selectedId} className={t.tender_id === selectedId ? "chosen" : ""} onClick={() => chooseTender(t.tender_id)}>
                  <span className="opt-text">
                    <strong>{t.name}</strong>
                    <code>{t.tender_id}{t.ministry ? ` · ${t.ministry}` : ""}</code>
                  </span>
                  {t.tender_id === selectedId && <Icon name="tick" size={16} />}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="topbar-right">
          <div className="status"><span className="status-dot" />Assistant online</div>
          <div className="bell-wrap">
            <button type="button" className="icon-btn bell-btn" onClick={() => { setShowTenderList(false); setShowNotifications((v) => !v); }} aria-label={`Notifications${unread ? `, ${unread} unread` : ""}`} aria-expanded={showNotifications}>
              <Icon name="bell" size={19} />
              {unread > 0 && <span className="badge">{unread}</span>}
            </button>
            {showNotifications && (
              <div className="popover notif-pop">
                <div className="popover-title">
                  <span>Notifications</span>
                  {unread > 0 && <button type="button" className="link-btn" onClick={markRead}>Mark all as read</button>}
                </div>
                {notifications.length ? (
                  <div className="notification-list">
                    {notifications.slice(0, 5).map((n) => <div className={`notification ${n.is_read ? "read" : "unread"}`} key={n.id}>{n.message}</div>)}
                  </div>
                ) : <p className="side-empty dark-text">No upcoming tender reminders.</p>}
              </div>
            )}
          </div>
        </div>
      </header>

      {(error || success) && <div className={`app-alert ${error ? "error" : "success"}`}>{error || success}<button onClick={() => { setError(""); setSuccess(""); }} aria-label="Dismiss"><Icon name="x" size={15} /></button></div>}

      <section className="chat-area">
        <div className="chat-inner">
          {/* Tender header + summary stay at the top of the chat, above all messages */}
          {(selected || !hasMessages) && (
            <div className="welcome-state">
              <div className="tender-intro">
                {selected ? <>
                  <code className="tender-id">{selected.tender_id}</code>
                  <h1>{selected.name}</h1>
                  {selected.ministry && <p><Icon name="landmark" size={16} />{selected.ministry}</p>}
                </> : <>
                  <h1>No tender selected</h1>
                  <p>Add a tender PDF from the sidebar, or ask a general question below.</p>
                </>}
              </div>

              {selected && (
                <section className="tender-summary" aria-label="Tender summary">
                  <h2>Tender summary</h2>
                  {SUMMARY_LABELS.map(([key, label]) => {
                    const item = summary[key];
                    const text = !item ? "Loading..." : item.status === "error" ? "Could not load this field." : item.answer;
                    const lines = summaryLines(text);
                    if (lines.length <= 1) return <p key={key}><strong>{label}:</strong> {renderBold(lines[0] || text)}</p>;
                    return (
                      <div key={key}>
                        <p><strong>{label}:</strong></p>
                        <ul style={{ margin: "4px 0 10px", paddingLeft: 22, listStyle: "disc" }}>
                          {lines.map((line, i) => <li key={i} style={{ margin: "6px 0", lineHeight: 1.6 }}>{renderBold(line)}</li>)}
                        </ul>
                      </div>
                    );
                  })}
                </section>
              )}
            </div>
          )}

          {messages.map((m, i) => m.role === "user" ? (
            <div className="message-row user" key={`${i}-${m.role}`}>
              <div className="message-bubble">{m.content}</div>
            </div>
          ) : (
            <div className="message-row assistant" key={`${i}-${m.role}`}>
              <div className="message-avatar"><Icon name="sparkles" size={16} /></div>
              <div className="message-content">
                <div className="message-label">TenderIQ Assistant</div>
                <div className="message-bubble">{m.content}</div>
                <div className="message-actions"><CopyButton text={String(m.content)} /></div>
              </div>
            </div>
          ))}

          {busy && <div className="message-row assistant"><div className="message-avatar"><Icon name="sparkles" size={16} /></div><div className="message-content"><div className="message-label">TenderIQ Assistant</div><div className="typing"><span/><span/><span/> Analyzing tender document…</div></div></div>}
          <div ref={endRef} />
        </div>
      </section>

      <div className="dock">
        {(
          <div className="chips-bar">
            <button type="button" className="chips-toggle" onClick={() => setShowQuickQuestions((p) => !p)} aria-expanded={showQuickQuestions}>
              <Icon name="sparkles" size={14} /> Quick questions <Icon name={showQuickQuestions ? "chevronDown" : "chevronRight"} size={14} />
            </button>
            {showQuickQuestions && (
              <div className="chips">
                {QUICK_QUESTIONS.map(([icon, label, prompt]) => (
                  <button key={label} className="chip" onClick={() => ask(prompt)} disabled={!selectedId || busy}>{label}</button>
                ))}
              </div>
            )}
          </div>
        )}

        <form className="composer" onSubmit={(e) => { e.preventDefault(); ask(question); }}>
          <textarea
            ref={textareaRef}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(question); } }}
            placeholder={selectedId ? "Ask about this tender or ask a general question..." : "Ask a general question, or select a tender for tender-specific questions..."}
            rows={1}
            disabled={busy}
          />
          <button className="send-button" disabled={!question.trim() || busy} aria-label="Send message"><Icon name="arrowUp" size={18} /></button>
        </form>
        <div className="composer-foot">
          <span>Enter to send · Shift + Enter for a new line</span>
          <span className="scope">Answering from <code>{scopeLabel}</code></span>
        </div>
      </div>
    </main>
  </div>;
}
