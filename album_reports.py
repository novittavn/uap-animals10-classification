"""FaunaLens results and dataset views. All counts come from the exported run."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_utils import CLASSES, INDONESIAN

ART = Path(__file__).resolve().parent / 'artifacts'
MODELS = {'CNN': 'cnn', 'MobileNetV2': 'mobilenetv2'}
SPLITS = {'train': 'Latih', 'validation': 'Validasi', 'test': 'Uji'}
INK, GOLD, GREEN = '#201f18', '#ffcf29', '#176953'
FONT = 'DM Sans, Arial, sans-serif'


def num(x):
    return f'{int(x):,}'.replace(',', '.')


def dec(x, digits=2):
    return f'{x:.{digits}f}'.replace('.', ',')


def pct(x, digits=2):
    return dec(100 * x, digits) + '%'


def duration(x):
    minutes, seconds = divmod(round(x), 60)
    return f'{minutes} mnt {seconds:02d} dtk'


def animal(key):
    return (f'<span class="aname"><img width="38" height="38" src="app/static/animals/{key}.webp" '
            f'alt="" loading="lazy">{INDONESIAN[key]}</span>')


def title(page, nav, heading, summary, photos):
    prints = ''.join(f'<span><img src="app/static/animals/{k}.webp" alt="">{INDONESIAN[k]}</span>'
                     for k in photos)
    st.markdown(f'<div class="top">{nav(page)}<div class="album-title"><div><h1>{heading}</h1>'
                f'<p>{summary}</p></div><div class="souvenirs" aria-hidden="true">{prints}</div>'
                '</div></div>', unsafe_allow_html=True)


def section(label, text=''):
    desc = f'<p>{text}</p>' if text else ''
    st.html(f'<div class="chapter"><h2>{label}</h2>{desc}</div>')


def table(label, headers, rows, kind='', total=None):
    def row(cells):
        return ('<tr><th scope="row">'+cells[0]+'</th>'+
                ''.join('<td>'+str(v)+'</td>' for v in cells[1:])+'</tr>')
    head = ''.join(f'<th scope="col">{h}</th>' for h in headers)
    foot = f'<tfoot>{row(total)}</tfoot>' if total else ''
    hint = '<div class="swipe">Geser ke samping untuk melihat semua kolom →</div>' if kind in ('wide','wide distribution','architecture') else ''
    return (f'{hint}<div class="paper-scroll {kind}" tabindex="0" role="region" aria-label="{label}">'
            f'<table class="ledger" aria-label="{label}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(map(row, rows))}</tbody>{foot}</table></div>')


def score_chart(df, best):
    metrics = [('accuracy','Akurasi'), ('precision_macro','Precision'), ('recall_macro','Recall'),
               ('f1_macro','F1-score')]
    bars = []
    for k, name in metrics:
        pair = []
        for model, css in [('CNN','inkbar'),('MobileNetV2','sunbar')]:
            score = df.loc[model,k]
            pair.append(f'<div class="barline {css}" title="{model} · {name} {pct(score)}">'
                        f'<span class="sr-model">{model}</span><span class="track">'
                        f'<span style="width:{100*score:.6f}%"></span></span><b>{pct(score)}</b></div>')
        bars.append(f'<div class="pair"><b>{name}</b><div>{"".join(pair)}</div></div>')
    return ('<div class="scoreboard"><h2>Skor pengujian</h2><div class="key-row">'
            '<span><i></i>CNN</span><span><i></i>MobileNetV2</span></div>'
            + ''.join(bars) +
            f'<p class="fine">{best} Precision, recall, dan F1 memberi bobot yang sama pada tiap kelas.</p></div>')


def training_table(df):
    rows = []
    for key, name, fmt in [('epochs_run','Total epoch',num), ('best_epoch','Epoch terbaik',num),
                            ('training_seconds','Waktu latih',duration), ('parameters','Parameter',num),
                            ('model_size_mb','Ukuran model',lambda x:dec(x)+' MB'),
                            ('f1_weighted','F1 berbobot',pct)]:
        rows.append([name] + [fmt(df.loc[m,key]) for m in MODELS])
    return ('<div class="trainnotes"><h2>Catatan pelatihan</h2>'+
            table('Ringkasan pelatihan', ['Aspek', *MODELS], rows, 'compact')+
            '<p class="fine">Epoch terbaik dipilih saat loss validasi paling rendah. Waktu latih bergantung pada perangkat dan jumlah epoch.</p></div>')


def curves():
    section('Kurva pelatihan', 'Garis utuh menunjukkan hasil latih dan garis putus-putus menunjukkan validasi. Klik legenda untuk menyembunyikan atau menampilkan garis.')
    metric_name = st.radio('Metrik kurva', ['Akurasi', 'Loss'], horizontal=True,
                           label_visibility='collapsed',key='curve_kind')
    metric = 'accuracy' if metric_name=='Akurasi' else 'loss'
    fig = go.Figure()
    last_epoch = 1
    for model,key in MODELS.items():
        h=pd.read_csv(ART/f'{key}_history.csv')
        last_epoch = max(last_epoch, int(h.epoch.max()))
        for prefix, dash, label in [('', 'solid', 'latih'), ('val_', 'dash', 'validasi')]:
            fmt = '.2%' if metric=='accuracy' else '.4f'
            fig.add_trace(go.Scatter(
                name=f'{model} · {label}',x=h.epoch,y=h[prefix+metric],
                line=dict(width=2.8,color=INK if key=='cnn' else '#b96a00',dash=dash),
                mode='lines+markers', marker=dict(size=6,symbol='circle' if not prefix else 'diamond'),
                hovertemplate=f'{model} · {label} %{{y:{fmt}}}<extra></extra>'))
    fig.update_layout(height=395,margin=dict(l=5,r=12,t=12,b=10),hovermode='x unified',
                      font=dict(family=FONT,size=13,color=INK),paper_bgcolor='#fff',plot_bgcolor='#fff',
                      legend=dict(orientation='h', yanchor='bottom', y=1.04, x=0, font_size=12),
                      separators=',.', hoverlabel=dict(bgcolor='#fffdf5'),dragmode=False)
    fig.update_xaxes(title='Epoch',showgrid=False,automargin=True,tickmode='array',
                     tickvals=sorted({1, last_epoch, *range(5, last_epoch, 5)}),
                     tickformat='d',fixedrange=True)
    fig.update_yaxes(title=metric_name,gridcolor='#e8e5dc',zeroline=False,automargin=True,
                     tickformat='.0%' if metric=='accuracy' else '.2f',fixedrange=True,
                     **({'range':[0,1.04]} if metric=='accuracy' else {'rangemode':'tozero'}))
    st.plotly_chart(fig,width='stretch',theme=None,config={'displayModeBar':False},key='training_curve')


def confusion(cm, display_pct):
    # Row-normalized colors allow comparison between unevenly represented classes.
    names = [INDONESIAN[c] for c in CLASSES]
    head = ''.join(f'<th scope="col"><span>{n}</span></th>' for n in names)
    body=[]
    for i, values in enumerate(cm.to_numpy()):
        cells=[]
        for j,v in enumerate(values):
            ratio=v/max(1,values.sum())
            val = (pct(ratio,1) if v else '0%') if display_pct else num(v)
            desc=f'{names[i]} diprediksi {names[j]} · {num(v)} foto ({pct(ratio)})'
            color = '#f6f5f0' if not v else (f'rgba(23,105,83,{.13+.87*ratio:.4f})' if i==j
                                             else f'rgba(255,194,12,{.19+.81*min(1,ratio/.20):.4f})')
            ink = '#fff' if (i==j and ratio>.67) else ('#696960' if not v else INK)
            cells.append(f'<td style="background:{color};color:{ink}" title="{desc}">{val}</td>')
        body.append(f'<tr><th scope="row">{names[i]}</th>{"".join(cells)}</tr>')
    return ('<div class="matrix-scroll" tabindex="0" role="region" aria-label="Matriks prediksi, geser untuk melihat semua kolom">'
            '<table class="grid-cm" aria-label="Baris aktual, kolom prediksi"><thead><tr><th>Prediksi →</th>'
            +head+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>')


def mistakes(cm):
    pairs=sorted([(int(cm.loc[a,b]),a,b) for a in CLASSES for b in CLASSES if a!=b and cm.loc[a,b]],reverse=True)
    correct=int(np.trace(cm.to_numpy()))
    wrong=int(cm.to_numpy().sum()-correct)
    items=''.join(f'<div class="miss">{animal(a)}<span>→</span>{animal(b)}<b>{num(v)}</b></div>'
                  for v,a,b in pairs[:4])
    return ('<div class="mistakes"><h3>Sering tertukar</h3>'
            f'<p>Dari {num(wrong)} prediksi keliru, berikut pasangan yang paling sering muncul.</p>'
            '<div class="miss labels"><span>Aktual</span><span></span><span>Prediksi</span><span>Foto</span></div>'
            +items+'</div>')


def class_results():
    section('Hasil per hewan', 'Baris menunjukkan hewan di foto. Kolom menunjukkan prediksi model.')
    col1,col2 = st.columns([1,1.25])
    selected=col1.selectbox('Model yang dianalisis',list(MODELS),index=1,key='focus_model')
    display_pct=col2.radio('Isi matriks',['Jumlah foto','Persentase per baris'],horizontal=True,key='units')!='Jumlah foto'
    key=MODELS[selected]
    cm=pd.read_csv(ART/f'{key}_confusion.csv',index_col=0).loc[CLASSES,CLASSES]
    st.html('<div class="matrix-zone"><div><div class="matrix-key"><b>Confusion matrix</b>'
            '<span>Benar</span><span>Keliru</span></div>'+confusion(cm,display_pct)+
            '<p class="fine">Warna mengikuti proporsi di setiap baris. Di layar kecil, geser tabel ke samping.</p></div>'
            +mistakes(cm)+'</div>')
    report=pd.read_csv(ART/f'{key}_report.csv',index_col=0).loc[CLASSES]
    weakest=report['f1-score'].idxmin()
    strongest=report['f1-score'].idxmax()
    st.html(f'<div class="captioned"><h3>Skor {selected} per kelas</h3><p>F1 tertinggi untuk {INDONESIAN[strongest].lower()} '
            f'({pct(report.loc[strongest,"f1-score"])}), terendah untuk {INDONESIAN[weakest].lower()} '
            f'({pct(report.loc[weakest,"f1-score"])}).</p></div>')
    order=st.selectbox('Urutkan skor',['F1 terendah','F1 tertinggi','Nama hewan'],key='rank',width=230)
    idx=sorted(CLASSES,key=INDONESIAN.get) if order=='Nama hewan' else report.sort_values('f1-score',ascending=order=='F1 terendah').index
    rows=[]
    for c in idx:
        row=report.loc[c]
        rows.append([animal(c),pct(row.precision),pct(row.recall),bar_value(row['f1-score'],pct(row['f1-score'])),num(row.support)])
    st.html(table('Skor tiap kelas', ['Hewan','Precision','Recall','F1-score','Foto uji'], rows, 'wide'))
    st.download_button('Unduh skor per kelas', (ART/f'{key}_report.csv').read_bytes(),
                       f'{key}_report.csv','text/csv',icon=':material/download:')


def bar_value(ratio, value):
    return (f'<div class="withbar"><span class="track"><span style="width:{100*ratio:.5f}%"></span>'
            f'</span><b>{value}</b></div>')


def evaluate(nav):
    df=pd.read_csv(ART/'comparison.csv').set_index('model',drop=False).loc[list(MODELS)]
    n=int(df.test_images.iloc[0])
    if df.test_images.nunique()!=1:
        raise ValueError('Jumlah foto uji untuk kedua model berbeda.')
    hits={m:num(round(n*df.loc[m,'accuracy'])) for m in MODELS}
    title('evaluation',nav,'Evaluasi model',
          f'Dari <b>{num(n)} foto uji</b> yang sama, MobileNetV2 mengenali hewan dengan benar pada <b>{hits["MobileNetV2"]} foto</b> dan CNN pada <b>{hits["CNN"]} foto</b>.',
          ['cat','dog'])
    st.caption('Skor di halaman ini mengukur klasifikasi 10 kelas sebelum penyaringan Unknown. Kemampuan menolak foto di luar kelas belum diukur pada data uji ini.')
    winner = df.f1_macro.idxmax()
    best = ('Kedua model memiliki F1 makro yang sama.' if np.isclose(*df.f1_macro)
            else f'<b>{winner}</b> meraih F1 makro tertinggi ({pct(df.loc[winner,"f1_macro"])}).')
    st.html('<div class="duet">'+score_chart(df,best)+training_table(df)+'</div>')
    st.download_button('Unduh perbandingan', (ART/'comparison.csv').read_bytes(),
                       'comparison.csv','text/csv', icon=':material/download:')
    curves()
    class_results()


@st.cache_data(show_spinner=False)
def count_photos(modified):
    """Use the actual split manifest. The modification time invalidates the cache."""
    manifest = pd.read_csv(ART/'split_manifest.csv', usecols=['label', 'split'])
    return pd.crosstab(manifest.label, manifest.split).reindex(
        index=CLASSES, columns=list(SPLITS), fill_value=0)


def split_chart(counts):
    totals = counts.sum()
    n = totals.sum()
    colors = [GOLD, INK, GREEN]
    purposes = ['Melatih model', 'Memilih epoch terbaik', 'Mengukur hasil akhir']
    stops, rows = [], []
    start = 0
    for (key, name), color, purpose in zip(SPLITS.items(), colors, purposes):
        portion = totals[key] / n
        end = start + 100 * portion
        stops.append(f'{color} {start:.6f}% {end:.6f}%')
        start = end
        rows.append([f'<span class="slice"><i style="background:{color}"></i>{name}</span>',
                     purpose, num(totals[key]), pct(portion,0)])
    return ('<div class="partition"><div class="ring" aria-hidden="true" '
            f'style="background:conic-gradient({",".join(stops)})"><div><b>{num(n)}</b>foto</div></div>'
            '<div><h2>Pembagian foto</h2>'+
            table('Pembagian dataset', ['Data','Kegunaan','Foto','Porsi'], rows, 'shares')+
            '<p class="fine">Kedua model memakai pembagian yang sama. Proporsi setiap jenis hewan dijaga di ketiga kelompok.</p></div></div>')


def distribution(counts):
    totals = counts.sum(axis=1)
    top, low = totals.idxmax(), totals.idxmin()
    section('Jumlah foto per hewan',
            f'Foto {INDONESIAN[top].lower()} paling banyak ({num(totals[top])}), '
            f'sedangkan foto {INDONESIAN[low].lower()} paling sedikit ({num(totals[low])}).')
    order = st.selectbox('Urutkan hewan', ['Foto terbanyak','Foto tersedikit','Nama hewan'],
                         key='photo_rank', width=230)
    idx = (sorted(CLASSES,key=INDONESIAN.get) if order=='Nama hewan' else
           totals.sort_values(ascending=order=='Foto tersedikit').index)
    rows = [[animal(c), bar_value(totals[c]/totals.max(),num(totals[c])),
             pct(totals[c]/totals.sum()), *[num(v) for v in counts.loc[c]]] for c in idx]
    foot = ['Semua hewan',num(totals.sum()),'100%',*[num(v) for v in counts.sum()]]
    st.html(table('Distribusi foto per hewan',['Hewan','Total foto','Porsi',*SPLITS.values()],
                  rows,'wide distribution',foot))
    export = counts.loc[idx].rename(columns=SPLITS,index=INDONESIAN)
    export.insert(0,'Total foto',export.sum(axis=1))
    export.insert(1,'Porsi (%)',(100*export['Total foto']/totals.sum()).round(2))
    st.download_button('Unduh pembagian foto',export.to_csv(index_label='Hewan').encode('utf-8-sig'),
                       'pembagian_foto.csv','text/csv',icon=':material/download:')


def methodology(s):
    section('Dari foto ke prediksi')
    scan = (f'Semua {num(s["files_found"])} foto lolos pemeriksaan. Tidak ada berkas rusak, duplikat identik, atau konflik label.'
            if s["files_found"]==s["usable_images"] else
            f'Dari {num(s["files_found"])} berkas, ada {num(s["invalid_images"])} foto rusak, '
            f'{num(s["duplicate_files"])} duplikat identik dan {num(s["conflicting_unique_images_removed"])} foto dengan label bertentangan.')
    steps = [
        ('Pemeriksaan foto', scan+' Foto yang hanya mirip secara visual masih bisa tersisa.'),
        ('Persiapan data', f'Foto dibagi per kelas dengan metode stratified split (seed {s["seed"]}). '
         f'Setiap foto diubah ke RGB berukuran {s["image_size"][0]} × {s["image_size"][1]} piksel. Hanya data latih yang mendapat augmentasi.'),
        ('Pelatihan', f'Kedua model memakai Adam dengan {s["batch_size"]} foto per batch selama maksimal {s["epochs_max"]} epoch. '
         'Pelatihan berhenti lebih awal jika loss validasi tidak lagi membaik.'),
        ('Pengujian', 'Untuk setiap model, bobot dengan loss validasi terendah diuji pada foto yang disisihkan sejak awal. '
         'Hasilnya dibandingkan lewat akurasi, precision, recall, F1 makro dan confusion matrix.')]
    notes = ''.join(f'<div><b>{i:02}</b><div><h3>{label}</h3><p>{text}</p></div></div>'
                    for i,(label,text) in enumerate(steps,1))
    st.html(f'<div class="method">{notes}</div>')
    st.html('<div class="captioned"><h3>Arsitektur model</h3></div>'+
            table('Arsitektur kedua model',['Komponen',*MODELS],[
                ['Ekstraksi fitur','4 blok konvolusi','Inverted residual dan depthwise separable convolution'],
                ['Bobot awal','Acak, dilatih dari awal','ImageNet, backbone dibekukan'],
                ['Klasifikasi',*['Global average pooling → dropout → dense 10']*2]],'architecture'))
    st.markdown('Sumber foto pelatihan dan pengujian dari [Animals-10 di Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10). '
                'Nama folder berbahasa Italia dipetakan ke label Inggris dan Indonesia. Foto ilustrasi di halaman ini berasal dari galeri beranda.')


def data_page(nav):
    summary = json.loads((ART/'dataset_summary.json').read_text(encoding='utf-8'))
    counts = count_photos((ART/'split_manifest.csv').stat().st_mtime_ns)
    if counts.sum().to_dict()!=summary['split_counts'] or counts.sum(axis=1).to_dict()!=summary['class_counts']:
        raise ValueError('Pembagian foto tidak cocok dengan ringkasan dataset.')
    title('dataset',nav,'Dataset Animals&#8209;10',
          f'<b>{num(summary["usable_images"])} foto</b> dari <b>{len(CLASSES)} jenis hewan</b> digunakan untuk melatih, memvalidasi, dan menguji CNN serta MobileNetV2.',
          ['elephant','butterfly'])
    st.html(split_chart(counts))
    distribution(counts)
    methodology(summary)
