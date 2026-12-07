from src.voice import mic_html, speak_html, speakable


def test_speakable_reads_money_percent_and_symbols_naturally():
    t = speakable("**Net spending** was ₹1,23,456 (up 12.5%) — savings −₹500 ⚠️")
    assert "1,23,456 rupees" in t and "12.5 percent" in t and "minus" in t and "Warning" in t
    assert "*" not in t and "₹" not in t


def test_speak_html_is_safe_to_embed():
    html = speak_html('Say </script><script>alert(1)</script> "hi"', nonce=3)
    assert html.count("</script>") == 1                       # the user text cannot close our script tag
    assert "SpeechSynthesisUtterance" in html and "answer #3" in html
    assert all(ord(c) < 128 for c in html.split("new SpeechSynthesisUtterance(")[1].split(");")[0])


def test_mic_html_has_fallbacks():
    html = mic_html()
    assert "webkitSpeechRecognition" in html and "Voice input needs Chrome or Edge" in html
    assert "stChatInputTextArea" in html and "Please type it" in html
