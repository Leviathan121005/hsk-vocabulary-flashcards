import { useCallback, useEffect, useRef, useState } from "react";

// The app teaches Mandarin, so only Mandarin voices are usable. Cantonese voices
// (zh-HK, yue) read the characters with the wrong language.
function getPreferredChineseLocale() {
  const browserLanguage = navigator.language?.toLowerCase() || "";
  return browserLanguage.startsWith("zh-tw") ? "zh-TW" : "zh-CN";
}

function normalizeLang(lang) {
  return (lang || "").toLowerCase().replace(/_/g, "-");
}

function isMandarinVoice(voice) {
  const lang = normalizeLang(voice.lang);
  if (lang.startsWith("cmn")) return true;
  if (!lang.startsWith("zh")) return false;
  return !lang.startsWith("zh-hk") && !lang.startsWith("zh-yue") && !lang.includes("yue");
}

function findMandarinVoice(voices) {
  const preferredLocale = getPreferredChineseLocale().toLowerCase();
  let bestVoice = null;
  let bestScore = -1;

  voices.forEach((voice) => {
    if (!isMandarinVoice(voice)) return;

    const name = voice.name.toLowerCase();
    const lang = normalizeLang(voice.lang);
    let score = 0;

    // Chrome's network voice, Edge/Windows voices, then Apple voices.
    if (name.includes("google 普通话") || name.includes("google mandarin")) score += 100;
    else if (name.includes("xiaoxiao") || name.includes("yunxi")) score += 95;
    else if (/(huihui|yaoyao|kangkang)/.test(name)) score += 85;
    else if (name.includes("tingting") || name.includes("meijia")) score += 80;
    else if (/(neural|premium|enhanced|natural)/.test(name)) score += 60;

    if (lang === preferredLocale || lang.endsWith(preferredLocale.slice(3))) score += 10;
    if (voice.localService) score += 5;

    if (score > bestScore) {
      bestVoice = voice;
      bestScore = score;
    }
  });

  return bestVoice;
}

export function useSpeech() {
  const [voice, setVoice] = useState(null);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [speakingText, setSpeakingText] = useState("");
  const [speechUnavailable, setSpeechUnavailable] = useState(false);
  const selectedVoiceRef = useRef(null);
  const speechRequestRef = useRef(0);

  useEffect(() => {
    if (!("speechSynthesis" in window)) return undefined;

    const loadVoice = () => {
      // Lock the first suitable system voice for this hook's lifetime. Browsers can
      // emit `voiceschanged` repeatedly as remote voices load, which must not alter
      // the voice mid-session.
      if (selectedVoiceRef.current) return;

      const selectedVoice = findMandarinVoice(window.speechSynthesis.getVoices());
      if (!selectedVoice) return;

      selectedVoiceRef.current = selectedVoice;
      setVoice(selectedVoice);
    };

    loadVoice();
    window.speechSynthesis.addEventListener("voiceschanged", loadVoice);

    return () => {
      window.speechSynthesis.removeEventListener("voiceschanged", loadVoice);
      speechRequestRef.current += 1;
      window.speechSynthesis.cancel();
      setSpeakingText("");
    };
  }, []);

  const speak = useCallback(
    (text, { onEnd } = {}) => {
      if (!("speechSynthesis" in window) || !text?.trim()) return;

      // The voice list loads asynchronously and `voiceschanged` is not always
      // fired before the first tap (notably Chrome on Windows), so look again.
      let activeVoice = voice || selectedVoiceRef.current;
      if (!activeVoice) {
        activeVoice = findMandarinVoice(window.speechSynthesis.getVoices());
        if (activeVoice) {
          selectedVoiceRef.current = activeVoice;
          setVoice(activeVoice);
        }
      }

      // Without a Mandarin voice the browser falls back to its default voice
      // (English on most Windows installs), which reads every hanzi as
      // "Chinese character". Silence plus a hint is better than that.
      if (!activeVoice) {
        setSpeechUnavailable(true);
        return;
      }
      setSpeechUnavailable(false);

      const requestId = speechRequestRef.current + 1;
      speechRequestRef.current = requestId;

      // Stop only a previous request. A short delay before the next `speak()` avoids
      // the Chromium/WebKit cancel-and-speak race that can clip a final syllable.
      window.speechSynthesis.cancel();

      setIsSpeaking(true);
      setSpeakingText(text.trim());

      window.setTimeout(() => {
        if (speechRequestRef.current !== requestId) return;

        const utterance = new SpeechSynthesisUtterance();
        const normalizedText = text.trim().normalize("NFKC");
        utterance.text = normalizedText;
        utterance.lang = activeVoice.lang || getPreferredChineseLocale();
        utterance.voice = activeVoice;
        utterance.volume = 1;
        utterance.rate = 0.67;
        utterance.pitch = 1;
        utterance.onend = () => {
          if (speechRequestRef.current !== requestId) return;
          setIsSpeaking(false);
          setSpeakingText("");
          onEnd?.();
        };
        utterance.onerror = () => {
          if (speechRequestRef.current !== requestId) return;
          setIsSpeaking(false);
          setSpeakingText("");
          onEnd?.();
        };

        window.speechSynthesis.speak(utterance);
      }, 80);
    },
    [voice]
  );

  const stop = useCallback(() => {
    if (!("speechSynthesis" in window)) return;

    speechRequestRef.current += 1;
    window.speechSynthesis.cancel();
    setIsSpeaking(false);
    setSpeakingText("");
  }, []);

  const dismissSpeechUnavailable = useCallback(() => setSpeechUnavailable(false), []);

  return { speak, stop, isSpeaking, speakingText, speechUnavailable, dismissSpeechUnavailable };
}

export default useSpeech;
