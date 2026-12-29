import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { LANGS, translate } from "./messages";

const STORAGE_KEY = "aq.lang";
const LanguageContext = createContext(null);

function readLang() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (LANGS.includes(saved)) return saved;
  } catch {
    // Storage can be blocked; fall back to Vietnamese.
  }
  return "vi";
}

export function LanguageProvider({ children }) {
  const [lang, setLangState] = useState(readLang);

  const setLang = useCallback((next) => {
    const value = LANGS.includes(next) ? next : "vi";
    setLangState(value);
    try {
      localStorage.setItem(STORAGE_KEY, value);
    } catch {
      // Ignore blocked storage.
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
    document.title = lang === "en" ? "Hanoi Air Quality" : "Chất lượng không khí Hà Nội";
  }, [lang]);

  const t = useCallback((key, vars) => translate(lang, key, vars), [lang]);
  const value = useMemo(() => ({ lang, setLang, t }), [lang, setLang, t]);
  return <LanguageContext.Provider value={value}>{children}</LanguageContext.Provider>;
}

export function useLanguage() {
  const ctx = useContext(LanguageContext);
  if (!ctx) throw new Error("useLanguage must be used inside LanguageProvider");
  return ctx;
}
