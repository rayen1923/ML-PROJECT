import threading
import webbrowser
import requests
from flask import Flask, render_template_string, request
from predict import analyse

app = Flask(__name__)

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Spotify Analyzer</title>
<style>
body{background:#121212;color:#eee;font-family:system-ui,sans-serif;max-width:820px;margin:auto;padding:20px}
h1,h2{color:#1ed760}input{width:70%;padding:12px;border-radius:24px;border:0}
button{padding:12px 24px;border-radius:24px;border:0;background:#1ed760;font-weight:bold;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.card{background:#1e1e1e;border-radius:12px;padding:14px}.big{font-size:1.5em}
table{width:100%;border-collapse:collapse}td{padding:6px;border-bottom:1px solid #333}a{color:#1ed760}
.err{color:#ff7b7b}
</style></head><body>
<h1>Spotify Analyzer</h1>
<form method="post"><input name="link" placeholder="Paste a Spotify track link" value="{{link}}" required>
<button>Analyze</button></form>
{% if error %}<p class="err">{{error}}</p>{% endif %}
{% if r %}
<h2>{{r.info.title}}</h2><p>{{r.info.artists}} · features from {{r.info.source}}</p>
<iframe src="https://open.spotify.com/embed/track/{{r.id}}" width="100%" height="152" frameborder="0" allow="encrypted-media"></iframe>
{% set p = r.prediction %}
<div class="grid">
<div class="card">1. Popular?<div class="big">{{"Yes" if p.popular else "No"}}</div>probability {{"%.0f"|format(p.popular_probability*100)}}%</div>
<div class="card">2. Genre group<div class="big">{{p.genres[0][0]}}</div>{% for g,s in p.genres %}{{g}} {{"%.0f"|format(s*100)}}%<br>{% endfor %}</div>
<div class="card">3. Popularity score<div class="big">{{"%.0f"|format(p.popularity_score)}}/100</div>
{% if r.info.real_popularity is defined %}in dataset: {{r.info.real_popularity}}{% endif %}</div>
<div class="card">4. Mood<div class="big">{{p.mood}}</div></div>
</div>
{% if r.info.used_in_training %}<p>This song was in the training data, so these predictions look better than for a new song.</p>{% endif %}
<h2>5. Similar songs</h2><table>{% for s in r.similar %}<tr><td><a href="https://open.spotify.com/track/{{s.id}}" target="_blank">{{s.title}}</a></td>
<td>{{s.artists}}</td><td>{{"%.2f"|format(s.similarity)}}</td></tr>{% endfor %}</table>
<h2>Features</h2><table>{% for k,v in r.features.items() %}<tr><td>{{k}}</td><td>{{"%.3f"|format(v)}}</td></tr>{% endfor %}</table>
{% endif %}</body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    link, result, error = request.form.get("link", "").strip(), None, None
    if link:
        try:
            result = analyse(link)
        except ValueError as e:
            error = str(e)
        except requests.RequestException:
            error = "Could not reach ReccoBeats. Check your connection and try again."
    return render_template_string(PAGE, link=link, r=result, error=error)


if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(port=5000)
