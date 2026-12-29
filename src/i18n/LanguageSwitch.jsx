import { useLanguage } from "./LanguageContext";

export default function LanguageSwitch({ tone = "light" }) {
  const { lang, setLang, t } = useLanguage();
  return (
    <div className={`lang-switch ${tone}`} role="group" aria-label={t("lang.switch")}>
      <button type="button" className={lang === "vi" ? "on" : ""} onClick={() => setLang("vi")} aria-pressed={lang === "vi"}>
        {t("lang.vi")}
      </button>
      <button type="button" className={lang === "en" ? "on" : ""} onClick={() => setLang("en")} aria-pressed={lang === "en"}>
        {t("lang.en")}
      </button>
    </div>
  );
}
