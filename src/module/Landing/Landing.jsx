import { useEffect, useRef, useState } from "react";
import { BANDS, formatValue, statusFor } from "../aqi";
import { IconArrowRight, IconForecast, IconHistory, IconMap, IconSpark } from "../Icons";
import { useLanguage } from "../../i18n/LanguageContext";
import LanguageSwitch from "../../i18n/LanguageSwitch";
import Orbit from "./Orbit";
import "./Landing.css";

function Reveal({ as: Tag = "div", children, className = "", delay = 0 }) {
  const ref = useRef(null);
  const [seen, setSeen] = useState(
    () => typeof IntersectionObserver === "undefined" || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
  );

  useEffect(() => {
    if (seen || !ref.current) return undefined;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setSeen(true);
          observer.disconnect();
        }
      },
      { threshold: 0.15 }
    );
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [seen]);

  return (
    <Tag ref={ref} className={`reveal ${seen ? "in" : ""} ${className}`} style={{ transitionDelay: `${delay}ms` }}>
      {children}
    </Tag>
  );
}

function Wave({ fill, flip = false, className = "" }) {
  return (
    <svg
      className={`lp-wave ${flip ? "flip" : ""} ${className}`}
      viewBox="0 0 1440 120"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <path d="M0 64C140 18 280 18 420 56S700 112 860 84 1180 8 1320 28L1440 48V120H0Z" fill={fill} />
    </svg>
  );
}

function Leaf({ className }) {
  return (
    <svg className={className} viewBox="0 0 120 160" aria-hidden="true">
      <path d="M60 4C20 40 8 86 60 156 112 86 100 40 60 4Z" fill="currentColor" />
      <path d="M60 22V150M60 70 38 52M60 98 34 78M60 70 82 52M60 98 86 78" stroke="#0b2a1f" strokeOpacity=".35" strokeWidth="2" fill="none" strokeLinecap="round" />
    </svg>
  );
}

function Rings({ className }) {
  return (
    <svg className={className} viewBox="0 0 600 600" fill="none" stroke="currentColor" aria-hidden="true">
      {[60, 120, 180, 240, 296].map((r, i) => (
        <circle key={r} cx="300" cy="300" r={r} strokeWidth="1.5" strokeOpacity={0.9 - i * 0.16} />
      ))}
    </svg>
  );
}

function Blob({ className }) {
  return (
    <svg className={className} viewBox="0 0 500 500" aria-hidden="true">
      <path
        d="M440 300C420 400 330 470 230 460 130 450 40 390 30 290 20 190 80 90 170 50 260 10 360 30 420 110 470 170 455 235 440 300Z"
        fill="currentColor"
      />
    </svg>
  );
}

export default function Landing({ user, onStart, onLogin }) {
  const { t } = useLanguage();
  const [scrolled, setScrolled] = useState(false);
  const [live, setLive] = useState(null);

  const features = [
    { Icon: IconMap, title: t("landing.featureMapTitle"), text: t("landing.featureMapText") },
    { Icon: IconForecast, title: t("landing.featureFcTitle"), text: t("landing.featureFcText") },
    { Icon: IconHistory, title: t("landing.featureHistTitle"), text: t("landing.featureHistText") },
    { Icon: IconSpark, title: t("landing.featureChatTitle"), text: t("landing.featureChatText") }
  ];
  const steps = [
    { n: "01", title: t("landing.step1Title"), text: t("landing.step1Text") },
    { n: "02", title: t("landing.step2Title"), text: t("landing.step2Text") },
    { n: "03", title: t("landing.step3Title"), text: t("landing.step3Text") }
  ];

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetch("/data/stations.json"), fetch("/data/air.json")])
      .then(async ([stationsRes, airRes]) => {
        if (!stationsRes.ok || !airRes.ok) throw new Error("static data");
        const meta = await stationsRes.json();
        const air = await airRes.json();
        const id = meta.defaultStationId ?? 4946812;
        const row = air[String(id)];
        if (!cancelled && row?.pm25 != null) setLive(row.pm25);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const status = statusFor(live, t);
  const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth" });

  return (
    <div className="lp">
      <header className={`lp-nav ${scrolled ? "solid" : ""}`}>
        <a className="lp-logo" href="#/" aria-label="Hanoi Air">
          <span>AQ</span>Hanoi Air
        </a>
        <nav aria-label={t("landing.nav")}>
          <button type="button" onClick={() => scrollTo("about")}>{t("landing.about")}</button>
          <button type="button" onClick={() => scrollTo("features")}>{t("landing.features")}</button>
          <button type="button" onClick={() => scrollTo("journey")}>{t("landing.journey")}</button>
        </nav>
        <div className="lp-nav-actions">
          <LanguageSwitch tone={scrolled ? "light" : "light"} />
          <button type="button" className="lp-login" onClick={onLogin}>
            {user ? t("landing.dashboard") : t("landing.login")}
          </button>
        </div>
      </header>

      <section className="lp-hero">
        <div className="lp-hero-bg" style={{ backgroundImage: "url(/images/hero-skyline.jpg)" }} />
        <div className="lp-hero-shade" />
        <div className="lp-hero-content">
          <span className="lp-eyebrow"><i />{t("landing.eyebrow")}</span>
          <h1>
            {t("landing.heroTitle")} <em>{t("landing.heroEm")}</em>
          </h1>
          <p>{t("landing.heroText")}</p>
          <div className="lp-actions">
            <button type="button" className="lp-cta" onClick={onStart}>
              {t("landing.start")}
              <IconArrowRight size={20} />
            </button>
            <button type="button" className="lp-ghost" onClick={() => scrollTo("about")}>{t("landing.more")}</button>
          </div>
        </div>

        <div className="lp-live" aria-live="polite">
          <span className="lp-live-dot" style={{ background: live == null ? "#9aa09b" : status.color }} />
          <div>
            <small>{t("landing.liveSmall")}</small>
            <strong>
              {live == null ? t("landing.loading") : <>{formatValue(live)} <span>µg/m³</span> · {status.label}</>}
            </strong>
          </div>
        </div>

        <Wave fill="#050f0b" />
      </section>

      <Orbit live={live} onStart={onStart} />

      <section className="lp-section lp-about" id="about">
        <Reveal className="lp-about-text">
          <span className="lp-kicker">{t("landing.aboutKicker")}</span>
          <h2>{t("landing.aboutTitle")}</h2>
          <p>{t("landing.aboutP1")}</p>
          <p>{t("landing.aboutP2")}</p>
          <dl className="lp-facts">
            <div><dt>6</dt><dd>{t("landing.stations")}</dd></div>
            <div><dt>30</dt><dd>{t("landing.historyDays")}</dd></div>
            <div><dt>+1h</dt><dd>{t("landing.labelT1")}</dd></div>
          </dl>
        </Reveal>

        <Reveal className="lp-about-photo" delay={120}>
          <Blob className="lp-shape blob" />
          <span className="lp-shape sun" />
          <Leaf className="lp-shape leaf" />
          <div className="lp-collage">
            <figure className="lp-tile arch">
              <img src="/images/hoan-kiem.jpg" alt={t("landing.hoanKiemAlt")} loading="lazy" />
              <figcaption>{t("landing.hoanKiem")}</figcaption>
            </figure>
            <figure className="lp-tile leafy">
              <img src="/images/one-pillar.jpg" alt={t("landing.onePillarAlt")} loading="lazy" />
              <figcaption>{t("landing.onePillar")}</figcaption>
            </figure>
            <figure className="lp-tile street">
              <img src="/images/flower-market.jpg" alt={t("landing.oldQuarterAlt")} loading="lazy" />
              <figcaption>{t("landing.oldQuarter")}</figcaption>
            </figure>
          </div>
          <div className="lp-photo-card">
            <span>{t("landing.mapThreshold")}</span>
            <strong>{t("landing.mapGood")}</strong>
            <div className="lp-bands">
              {BANDS.map((b) => <i key={b.className} style={{ background: b.color }} title={`${t(`bands.${b.className}`)} ${b.range}`} />)}
            </div>
          </div>
        </Reveal>
      </section>

      <section className="lp-features" id="features">
        <Wave fill="#fff" flip className="top" />
        <div className="lp-section lp-inner">
          <Reveal>
            <span className="lp-kicker">{t("landing.featuresKicker")}</span>
            <h2>{t("landing.featuresTitle")}</h2>
          </Reveal>
          <div className="lp-grid">
            {features.map(({ Icon, title, text }, i) => (
              <Reveal key={title} className={`lp-card tone-${i + 1}`} delay={i * 80}>
                <span className={`lp-icon s-${i + 1}`}><Icon size={22} /></span>
                <small className="lp-card-no">0{i + 1}</small>
                <h3>{title}</h3>
                <p>{text}</p>
              </Reveal>
            ))}
          </div>

          <Reveal className="lp-wide">
            <img src="/images/long-bien.jpg" alt={t("landing.longBienAlt")} loading="lazy" />
            <div className="lp-wide-shade" />
            <div className="lp-wide-text">
              <h3>{t("landing.sourceTitle")}</h3>
              <p>{t("landing.sourceText")}</p>
            </div>
          </Reveal>
        </div>
        <Wave fill="#fff" />
      </section>

      <section className="lp-section lp-journey" id="journey">
        <span className="lp-dots" aria-hidden="true" />
        <Reveal>
          <span className="lp-kicker">{t("landing.journeyKicker")}</span>
          <h2>{t("landing.journeyTitle")}</h2>
        </Reveal>
        <ol className="lp-steps">
          {steps.map((s, i) => (
            <Reveal as="li" key={s.n} className={`lp-step step-${i + 1}`} delay={i * 100}>
              <span className="lp-step-no">{s.n}</span>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
            </Reveal>
          ))}
        </ol>
      </section>

      <section className="lp-final">
        <Wave fill="#fff" flip className="top" />
        <Rings className="lp-rings" />
        <Leaf className="lp-leaf one" />
        <Leaf className="lp-leaf two" />
        <Leaf className="lp-leaf three" />
        <Reveal className="lp-final-inner">
          <h2>{t("landing.finalTitle")}</h2>
          <p>{t("landing.finalText")}</p>
          <button type="button" className="lp-cta" onClick={onStart}>
            {t("landing.start")}
            <IconArrowRight size={20} />
          </button>
        </Reveal>
      </section>

      <footer className="lp-footer">
        <div>
          <strong>Hanoi Air · Air Quality Prediction 2026</strong>
          <p>{t("landing.footerData")}</p>
        </div>
        <p>{t("landing.footerPhotos")}</p>
      </footer>
    </div>
  );
}
