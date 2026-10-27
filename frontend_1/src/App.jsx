import React, { useEffect, useMemo, useRef, useState } from "react";
import "./styles.css";
import "./chat-history.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000/api";
const QUICK_QUESTIONS = [
  ["💰", "EMD Amount", "What is the EMD amount?"],
  ["🗓", "Bid Closing Date", "What is the bid closing date?"],
  ["📊", "Minimum Turnover", "What is the minimum turnover?"],
  ["📋", "Documents Required", "What documents are required?"],
  ["🎯", "Eligibility", "What are the eligibility requirements?"],
  ["🧾", "Past Experience", "What is the past experience requirement?"],

  ["✅", "Bid to RA Enabled", "Is bid to RA enabled for this tender?"],
  ["💸", "EMD Exemption", "Is EMD exemption applicable to this tender?"],
  ["📅", "Start Date", "What is the start date of this tender?"],
];

async function request(path, { token, ...options } = {}) {
  const headers = { ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }), ...(token ? { Authorization: `Bearer ${token}` } : {}), ...options.headers };
  const response = await fetch(`${API}${path}`, { ...options, headers });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || data.message || "Something went wrong.");
  return data;
}

function Brand() {
  return (
    <div className="brand">
      <img className="brand-company-logo" src="/guardinger-logo.png" alt="Guardinger Advanced Technologies" />
      <div className="brand-product">
        <div className="brand-title">TenderIQ</div>
        <div className="brand-subtitle">TENDER DOCUMENT INTELLIGENCE</div>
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
      <section className="auth-showcase">
        <div className="auth-company-lockup">
          <img src="/guardinger-logo.png" alt="Guardinger Advanced Technologies" className="auth-company-logo" />
          <span className="company-caption">GUARDINGER TECHNOLOGY</span>
        </div>
        <div className="showcase-copy">
          <span className="eyebrow"><span className="eyebrow-dot" /> AI-POWERED PROCUREMENT INTELLIGENCE</span>
          <h1>Make every tender<br /><span>decision smarter.</span></h1>
          <p>Understand tender documents faster with a focused AI assistant built to help you find key requirements, dates and eligibility details.</p>
          <div className="showcase-features">
            <div><span className="feature-check">✓</span><span><strong>Understand documents</strong><small>Ask questions in natural language</small></span></div>
            <div><span className="feature-check">✓</span><span><strong>Find key requirements</strong><small>Review dates, EMD and eligibility</small></span></div>
            <div><span className="feature-check">✓</span><span><strong>Keep work organized</strong><small>Return to tenders and saved chats</small></span></div>
          </div>
        </div>
        <div className="showcase-footer">GUARDINGER TECHNOLOGY PVT. LTD. <span>•</span> TENDERIQ</div>
      </section>

      <section className="auth-form-side">
        <div className="auth-card">
          <div className="auth-mobile-brand"><img src="/guardinger-logo.png" alt="Guardinger Advanced Technologies" /></div>
          <div className="auth-intro">
            <span className="auth-kicker">TENDERIQ WORKSPACE</span>
            <h2>{tab === "login" ? "Welcome back" : "Create your account"}</h2>
            <p>{tab === "login" ? "Sign in to continue to your tender workspace." : "Create an account to start analyzing tenders."}</p>
          </div>
          <div className="auth-tabs" role="tablist" aria-label="Authentication options">
            <button type="button" role="tab" aria-selected={tab === "login"} className={tab === "login" ? "active" : ""} onClick={() => { setTab("login"); setNotice(null); }}>Sign in</button>
            <button type="button" role="tab" aria-selected={tab === "signup"} className={tab === "signup" ? "active" : ""} onClick={() => { setTab("signup"); setNotice(null); }}>Create account</button>
          </div>
          <form onSubmit={submit}>
            {tab === "signup" && <label>Full name<input value={form.name} onChange={set("name")} placeholder="Enter your full name" autoComplete="name" /></label>}
            <label>Email address<input type="email" value={form.email} onChange={set("email")} placeholder="you@company.com" autoComplete="email" /></label>
            <label>Password<div className="password-wrap"><input type={showPassword ? "text" : "password"} value={form.password} onChange={set("password")} placeholder={tab === "login" ? "Enter your password" : "Create a password (6+ characters)"} autoComplete={tab === "login" ? "current-password" : "new-password"} /><button type="button" className="password-toggle" onClick={() => setShowPassword((v) => !v)} aria-label={showPassword ? "Hide password" : "Show password"}>{showPassword ? "Hide" : "Show"}</button></div></label>
            {tab === "signup" && <label>Confirm password<div className="password-wrap"><input type={showConfirm ? "text" : "password"} value={form.confirm} onChange={set("confirm")} placeholder="Re-enter your password" autoComplete="new-password" /><button type="button" className="password-toggle" onClick={() => setShowConfirm((v) => !v)} aria-label={showConfirm ? "Hide confirmation password" : "Show confirmation password"}>{showConfirm ? "Hide" : "Show"}</button></div></label>}
            {notice && <div className={`notice ${notice.type}`} role="status">{notice.text}</div>}
            <button className="primary full auth-submit" disabled={busy}>{busy ? "Please wait…" : tab === "login" ? "Sign in to TenderIQ  →" : "Create account  →"}</button>
          </form>
          <p className="auth-security-note"><span>▣</span> Secure access to your tender workspace</p>
        </div>
        <footer className="auth-bottom">© {new Date().getFullYear()} Guardinger Technology Pvt. Ltd. <span>•</span> TenderIQ</footer>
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
  const [showNotifications, setShowNotifications] = useState(true);

  const [showQuickQuestions, setShowQuickQuestions] = useState(true);
  const [showChatHistory, setShowChatHistory] = useState(true);

  const endRef = useRef(null);
  const selected = useMemo(() => tenders.find((t) => t.tender_id === selectedId), [tenders, selectedId]);
  const unread = notifications.filter((n) => !n.is_read).length;

  useEffect(() => { if (session?.token) localStorage.setItem("tenderiq-session", JSON.stringify(session)); else localStorage.removeItem("tenderiq-session"); }, [session]);
  useEffect(() => { if (!session?.token) return; (async () => { try { await request("/me", { token: session.token }); await Promise.all([loadTenders(), loadNotifications(), loadChatHistory()]); } catch { setSession(null); } })(); }, [session?.token]);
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
  async function logout() { try { await request("/auth/logout", { token: session.token, method: "POST" }); } catch {} setSession(null); setMessages([]); setChatHistory([]); setActiveChatId(null); setTenders([]); setNotifications([]); }
  if (!session?.token) return <AuthPage onLogin={setSession} />;

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="sidebar-scroll">
        <section className="notification-section">
          <button className="section-heading heading-toggle" onClick={() => setShowNotifications((v) => !v)}>🔔 Notifications {unread > 0 && <span className="count">{unread}</span>}<span className="chevron">{showNotifications ? "⌄" : "›"}</span></button>
          {showNotifications && <>{notifications.length ? <div className="notification-list">{notifications.slice(0, 5).map((n) => <div className={`notification ${n.is_read ? "read" : "unread"}`} key={n.id}>{n.message}</div>)}</div> : <p className="muted small">No upcoming tender reminders.</p>}{unread > 0 && <button className="outline full small-button" onClick={markRead}>✓ Mark all as read</button>}</>}
        </section>
        <div className="divider" />
        <Brand />
        <div className="divider" />
        <button className="outline full new-chat" onClick={newChat}>＋ New Chat</button>
        <section className="side-section chat-history-section">
          <button
            type="button"
            className="section-heading heading-toggle"
            onClick={() => setShowChatHistory((prev) => !prev)}
            aria-expanded={showChatHistory}
            aria-label={
              showChatHistory
                ? "Collapse Chat History"
                : "Expand Chat History"
            }
          >
            <span>🕘 Chat History</span>

            <span className="chevron">
              {showChatHistory ? "⌄" : "›"}
            </span>
          </button>

          {showChatHistory && (
            <>
              {chatHistory.length === 0 ? (
                <p className="muted small">
                  Your saved chats will appear here.
                </p>
              ) : (
                <div className="chat-history-list">
                  {chatHistory.map((chat) => (
                    <div
                      className={`history-item ${
                        activeChatId === chat.id ? "active" : ""
                      }`}
                      key={chat.id}
                    >
                      <button
                        className="history-open"
                        title={`${chat.title || "New Chat"}${
                          chat.tender_id ? ` (${chat.tender_id})` : ""
                        }`}
                        onClick={() => openChat(chat.id)}
                        disabled={historyBusy}
                      >
                        {chat.title || "New Chat"}
                        {chat.tender_id && ` (${chat.tender_id})`}
                      </button>

                      <button
                        className="history-delete"
                        title="Delete chat"
                        aria-label={`Delete ${chat.title}`}
                        onClick={() => deleteChat(chat.id)}
                      >
                        ×
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </section>
        <section className="side-section">
          <div className="section-heading">📄 Add New Tender</div>
          <label className="file-drop" htmlFor="pdf-upload"><span className="file-symbol">↑</span><span>{file ? file.name : "Choose a tender PDF"}</span><small>PDF files only</small></label>
          <input id="pdf-upload" type="file" accept="application/pdf,.pdf" onChange={(e) => setFile(e.target.files?.[0] || null)} hidden />
          <button className="outline full" disabled={!file || uploading} onClick={upload}>{uploading ? "Processing tender…" : "＋ Add PDF"}</button>
          {uploading && <div className="progress-note">Extracting and indexing your tender document. This may take a few minutes.</div>}
        </section>
        <div className="divider" />
        <section className="side-section">
          <div className="section-heading">🎯 Select Tender</div>
          <button className="tender-picker" onClick={() => setShowTenderList((v) => !v)}>{selected ? <><strong>{selected.tender_id}</strong><span>{selected.name}</span></> : "No tenders available"}<span className="picker-arrow">⌄</span></button>
          {showTenderList && <div className="tender-options">{tenders.map((t) => <button key={t.tender_id} className={t.tender_id === selectedId ? "chosen" : ""} onClick={() => chooseTender(t.tender_id)}><strong>{t.tender_id}</strong><span>{t.name}</span></button>)}</div>}
        </section>
        <div className="divider" />



        <section className="side-section quick-questions-section">

          {/* Quick Questions Heading */}
          <button
            type="button"
            className="section-heading heading-toggle"
            onClick={() => setShowQuickQuestions((prev) => !prev)}
            aria-expanded={showQuickQuestions}
            aria-label={
              showQuickQuestions
                ? "Collapse Quick Questions"
                : "Expand Quick Questions"
            }
          >
            <span>⚡ Quick Questions</span>

            <span className="chevron">
              {showQuickQuestions ? "⌄" : "›"}
            </span>
          </button>

          {/* Questions are visible only when expanded */}
          {showQuickQuestions && (
            <div className="quick-list">
              {QUICK_QUESTIONS.map(([icon, label, prompt]) => (
                <button
                  key={label}
                  className="quick-button"
                  onClick={() => ask(prompt)}
                  disabled={!selectedId || busy}
                >
                  <span>{icon}</span>
                  {label}
                  <span className="quick-arrow">↗</span>
                </button>
              ))}
            </div>
          )}
        </section>


        <div className="divider" />
        <button className="outline full clear-button" onClick={newChat}>＋ Start a New Conversation</button>
      </div>
      <div className="account">
        <div className="account-card"><div className="avatar">{(session.user?.name || "U").charAt(0).toUpperCase()}</div><div className="account-text"><strong>{session.user?.name}</strong><span>{session.user?.email}</span></div></div>
        <button className="logout-button" onClick={logout}>↪ Logout</button>
      </div>
    </aside>
    <main className="main-panel">
      <header className="topbar"><div className="topbar-brand"><Brand /></div><div className="app-heading"><strong>Tender Intelligence Assistant</strong><span>Ask questions and get answers directly from your tender documents</span></div></header>
      <section className="tender-hero"><div className="hero-icon">📄</div><div className="hero-id">{selected?.tender_id || "Select a tender to begin"}</div><h1>{selected?.name || "TenderIQ"}</h1><p>🏛 {selected?.ministry || "Tender Intelligence Assistant"}</p><div className="online-pill"><span />AI Assistant Online</div></section>
      {unread > 0 && <div className="reminder-banner">🔔 You have {unread} tender reminder(s). Check the Notifications section in the sidebar.</div>}
      {(error || success) && <div className={`app-alert ${error ? "error" : "success"}`}>{error || success}<button onClick={() => {setError("");setSuccess("")}}>×</button></div>}
      <section className="chat-area">
        {messages.length === 0 && <div className="welcome-state"><div className="welcome-icon">✦</div><h2>How can I help you today?</h2><p>Ask anything about the selected tender, or choose a quick question from the sidebar.</p></div>}
        {messages.map((m, i) => <div className={`message-row ${m.role}`} key={`${i}-${m.role}`}><div className="message-avatar">{m.role === "user" ? "👤" : "🤖"}</div><div className="message-content"><div className="message-label">{m.role === "user" ? "You" : "TenderIQ Assistant"}</div><div className="message-bubble">{m.content}</div></div></div>)}
        {busy && <div className="message-row assistant"><div className="message-avatar">🤖</div><div className="message-content"><div className="message-label">TenderIQ Assistant</div><div className="typing"><span/><span/><span/> Analyzing tender document…</div></div></div>}
        <div ref={endRef} />
      </section>
      <form className="composer" onSubmit={(e) => { e.preventDefault(); ask(question); }}><textarea value={question} onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(question); } }} placeholder={selectedId ? "Ask about this tender or ask a general question..." : "Ask a general question, or select a tender for tender-specific questions..."} rows={1} disabled={busy} /><button className="send-button" disabled={!question.trim() || busy} aria-label="Send message">↑</button><div className="composer-hint">Enter to send · Shift + Enter for a new line</div></form>
    </main>
  </div>;
}
