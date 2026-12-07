"""Voice helpers for the Ask SpendSense page. Pure string builders (no Streamlit import), so they are testable.

Voice input uses the browser's Web Speech API (SpeechRecognition). In Chrome that audio is processed by Google's
servers; typed questions never leave your machine. It works in Chrome and Edge and needs microphone permission.
Spoken answers use the browser's speechSynthesis (on-device voices).
"""
import json
import re


def speakable(text):
    """Turn an answer (Markdown with ₹ amounts) into text that reads naturally aloud."""
    t = str(text or "")
    t = re.sub(r"[*_`#>]+", "", t)
    t = t.replace("⚠️", "Warning:").replace("−", "minus ").replace("÷", " divided by ").replace("×", " times ")
    t = re.sub(r"₹\s?(-?[\d,]+(?:\.\d+)?)", lambda m: f"{m.group(1)} rupees", t)
    t = re.sub(r"(\d)\s?%", r"\1 percent", t)
    t = re.sub(r"\n\s*\n", ". ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _js_string(text):
    """JSON-encode for safe use inside a <script>: ASCII-only, and '</' cannot close the script tag."""
    return json.dumps(text, ensure_ascii=True).replace("</", "<\\/")


def speak_html(text, nonce=0):
    """HTML snippet that reads `text` aloud once when it loads. `nonce` makes each snippet unique so it re-runs."""
    return f"""<script>/* answer #{int(nonce)} */
(function () {{
  try {{
    var s = window.speechSynthesis;
    if (!s) return;
    s.cancel();
    var u = new SpeechSynthesisUtterance({_js_string(speakable(text))});
    u.lang = 'en-IN';
    s.speak(u);
  }} catch (e) {{}}
}})();
</script>"""


def mic_html():
    """A microphone button that listens once, then types the question into the chat box and sends it."""
    return """<style>
  body { margin: 0; font-family: "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif; color: #F2EFE6; }
  button { background: #F6A21E; color: #081A1F; font-weight: 600; border: 0; border-radius: 10px; padding: 9px 16px; font-size: 14px; cursor: pointer; }
  button:disabled { background: #2a4048; color: #93A9AD; cursor: not-allowed; }
  button.listening { background: #FF6B5E; color: #fff; }
  #status { margin-left: 12px; font-size: 13px; color: #93A9AD; }
</style>
<button id="mic">🎤 Speak a question</button><span id="status">Click, allow the microphone, then ask.</span>
<script>
(function () {
  var btn = document.getElementById('mic'), status = document.getElementById('status');
  var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { btn.disabled = true; status.textContent = 'Voice input needs Chrome or Edge. You can still type your question.'; return; }
  var rec = new SR();
  rec.lang = 'en-IN'; rec.interimResults = false; rec.maxAlternatives = 1;

  function send(text) {
    try {
      var doc = window.parent.document;
      var box = doc.querySelector('textarea[data-testid="stChatInputTextArea"]') || doc.querySelector('[data-testid="stChatInput"] textarea');
      if (!box) throw new Error('chat box not found');
      var setter = Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype, 'value').set;
      setter.call(box, text);
      box.dispatchEvent(new Event('input', { bubbles: true }));
      setTimeout(function () {
        var go = doc.querySelector('[data-testid="stChatInputSubmitButton"]');
        if (go) { go.click(); }
        else { box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true })); }
      }, 200);
    } catch (err) {
      status.textContent = 'Heard: "' + text + '", but could not send it automatically. Please type it.';
    }
  }

  btn.onclick = function () {
    try { rec.start(); btn.classList.add('listening'); status.textContent = 'Listening...'; } catch (e) {}
  };
  rec.onresult = function (e) { var text = e.results[0][0].transcript; status.textContent = 'Heard: "' + text + '"'; send(text); };
  rec.onerror = function (e) { status.textContent = 'Could not hear you (' + e.error + '). Check the microphone permission, or type instead.'; };
  rec.onend = function () { btn.classList.remove('listening'); };
})();
</script>"""
