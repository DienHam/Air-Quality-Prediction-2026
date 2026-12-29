import { useState } from "react";
import { loginAccount, registerAccount } from "./auth";
import { IconArrowRight } from "../Icons";
import { useLanguage } from "../../i18n/LanguageContext";
import LanguageSwitch from "../../i18n/LanguageSwitch";
import "./Auth.css";

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export default function Login({ onSuccess, onGuest, onBack }) {
  const { t } = useLanguage();
  const [mode, setMode] = useState("login");
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [remember, setRemember] = useState(true);
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const isRegister = mode === "register";
  const set = (key) => (event) => setForm((f) => ({ ...f, [key]: event.target.value }));

  function switchMode(next) {
    setMode(next);
    setError("");
  }

  function showError(code) {
    const key = `auth.${code}`;
    const text = t(key);
    setError(typeof text === "string" && text !== key ? text : t("auth.errGeneric"));
  }

  async function submit(event) {
    event.preventDefault();
    if (isRegister && !form.name.trim()) return setError(t("auth.errName"));
    if (!EMAIL_RE.test(form.email.trim())) return setError(t("auth.errEmail"));
    if (form.password.length < 6) return setError(t("auth.errPassword"));

    setBusy(true);
    setError("");
    try {
      const user = isRegister ? await registerAccount(form) : await loginAccount(form);
      onSuccess(user, remember);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth">
      <aside className="auth-visual" style={{ backgroundImage: "url(/images/hoan-kiem.jpg)" }}>
        <div className="auth-visual-shade" />
        <button type="button" className="auth-back light" onClick={onBack}>{t("auth.back")}</button>
        <blockquote>
          <p>{t("auth.quote")}<br /><em>{t("auth.quoteEm")}</em></p>
          <footer>{t("auth.quotePlace")}</footer>
        </blockquote>
      </aside>

      <section className="auth-panel">
        <div className="auth-tools">
          <LanguageSwitch />
        </div>
        <button type="button" className="auth-back dark" onClick={onBack}>{t("auth.back")}</button>

        <div className="auth-card">
          <div className="auth-logo">AQ</div>
          <h1>{isRegister ? t("auth.registerTitle") : t("auth.loginTitle")}</h1>
          <p className="auth-sub">
            {isRegister ? t("auth.registerSub") : t("auth.loginSub")}
          </p>

          <div className="auth-tabs" role="tablist" aria-label={t("auth.mode")}>
            <button type="button" role="tab" aria-selected={!isRegister} className={!isRegister ? "on" : ""} onClick={() => switchMode("login")}>{t("auth.login")}</button>
            <button type="button" role="tab" aria-selected={isRegister} className={isRegister ? "on" : ""} onClick={() => switchMode("register")}>{t("auth.register")}</button>
          </div>

          <form onSubmit={submit} noValidate>
            {isRegister && (
              <label className="field">
                <span>{t("auth.name")}</span>
                <input value={form.name} onChange={set("name")} autoComplete="name" placeholder={t("auth.namePh")} />
              </label>
            )}
            <label className="field">
              <span>Email</span>
              <input type="email" value={form.email} onChange={set("email")} autoComplete="email" placeholder="ban@example.com" />
            </label>
            <label className="field">
              <span>{t("auth.password")}</span>
              <div className="password">
                <input
                  type={showPassword ? "text" : "password"}
                  value={form.password}
                  onChange={set("password")}
                  autoComplete={isRegister ? "new-password" : "current-password"}
                  placeholder={t("auth.passwordPh")}
                />
                <button type="button" onClick={() => setShowPassword((v) => !v)} aria-pressed={showPassword}>
                  {showPassword ? t("auth.hide") : t("auth.show")}
                </button>
              </div>
            </label>

            <label className="check">
              <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
              {t("auth.remember")}
            </label>

            {error && <div className="auth-error" role="alert">{error}</div>}

            <button type="submit" className="auth-submit" disabled={busy}>
              {busy ? t("auth.busy") : isRegister ? t("auth.registerTitle") : t("auth.login")}
              {!busy && <IconArrowRight size={18} />}
            </button>
          </form>

          <div className="auth-or"><span>{t("auth.or")}</span></div>
          <button type="button" className="auth-guest" onClick={onGuest}>{t("auth.guest")}</button>

          <p className="auth-note">
            {t("auth.note")}
          </p>
        </div>
      </section>
    </main>
  );
}
