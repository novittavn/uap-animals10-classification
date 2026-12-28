"""FaunaLens — Animals-10 classification and comparative evaluation dashboard."""
from pathlib import Path
from io import BytesIO
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from rejection import (MIN_ALIGNMENT, MIN_CONFIDENCE, checked_probabilities,
                       feature_alignment, rejection_reason)
from album_reports import evaluate, data_page, MODELS
from PIL import Image, ImageOps, UnidentifiedImageError
from data_utils import CLASSES, INDONESIAN, IMAGE_SIZE

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
# Shared palette: high-contrast ink, sun yellow, and quiet green for data.
PINE, MOSS, AMBER, CLOUD = '#201F1A', '#176953', '#E7A414', '#FFFFFF'
STATIC = ROOT / 'static'

st.set_page_config(page_title='FaunaLens | Kenali 10 jenis hewan', page_icon=':material/pets:', layout='wide')
st.html(STATIC / "style.css")

def render_html(value):
    st.markdown(value, unsafe_allow_html=True)


def nav(page):
    logo = """<svg width="44" height="44" viewBox="0 0 54 54" aria-hidden="true" fill="currentColor">
    <circle cx="23" cy="22" r="19" fill="none" stroke="currentColor" stroke-width="4"/>
    <path d="M37 36L49 48" stroke="currentColor" stroke-linecap="round" stroke-width="7"/>
    <g transform="rotate(-16 23 22)"><ellipse cx="13" cy="20" rx="2.7" ry="3.9" transform="rotate(-25 13 20)"/>
    <ellipse cx="19.5" cy="15" rx="2.8" ry="4"/><ellipse cx="27" cy="15" rx="2.8" ry="4"/>
    <ellipse cx="33" cy="20" rx="2.6" ry="3.9" transform="rotate(25 33 20)"/>
    <path d="M16 26q7-11 14 0c4 6-1 8-5 6q-2-1-4 0c-5 2-9-1-5-6"/></g></svg>"""
    links = [('home','Beranda'),('evaluation','Evaluasi model'),('dataset','Dataset')]
    items=''.join(f'<a href="?page={slug}" target="_self"'+(' aria-current="page"' if slug==page else '')+f'>{name}</a>' for slug,name in links)
    return (f'<nav aria-label="Navigasi utama" class="nav"><a class="brand" target="_self" href="?page=home">{logo}FaunaLens</a>'
            f'<div class="menu">{items}</div><a class="guide" href="?page=help" target="_self">'
            '<svg viewBox="0 0 24 24" width="21" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9.5"/><path d="M9.4 9.2c.3-3.5 5.7-3.6 5.5-.1 0 2.1-3 2.5-3 4.5m0 3.3v.15"/></svg>Panduan</a></nav>')


def footer():
    render_html('<footer><b>FaunaLens</b><span>Novita Dian Nazarina · 202310370311395</span><span>UAP Machine Learning</span></footer>')


def page_head(title, description, icon=None):
    render_html(f'<div class="intro"><h1>{title}</h1><p>{description}</p></div>')


def plot_layout(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=15,r=15,t=32,b=22), paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(color=PINE,family='DM Sans, Arial, sans-serif',size=13),legend_title_text='',legend=dict(orientation='h',yanchor='bottom',y=1.01,xanchor='left',x=0))
    fig.update_xaxes(gridcolor='#E8E0D2',zerolinecolor='#E8E0D2',automargin=True)
    fig.update_yaxes(gridcolor='#E8E0D2',zerolinecolor='#E8E0D2',automargin=True)
    return fig


def ready():
    return (ART/'comparison.csv').exists() and all((ART/f'{key}.keras').is_file() for key in MODELS.values())


@st.cache_resource(show_spinner=False)
def load_model(name, modified):
    import tensorflow as tf
    return tf.keras.models.load_model(ART/f'{name}.keras', compile=False)


def predict(model, arr):
    return np.asarray(model(arr, training=False))[0]


@st.cache_resource(show_spinner=False)
def mobile_probe(modified):
    """Return both the embedding and probabilities in a single frozen forward pass."""
    import tensorflow as tf
    model = load_model('mobilenetv2', modified)
    head = model.get_layer('logits')
    probe = tf.keras.Model(model.inputs[0], [head.input, model.output])
    return probe, head.kernel.numpy()


def identify(arr, choice, cam):
    # The same visual check runs for uploads, camera, samples, and CNN-only mode.
    stamp = (ART / 'mobilenetv2.keras').stat().st_mtime_ns
    probe, kernel = mobile_probe(stamp)
    features, output = probe(arr, training=False)
    mobile = checked_probabilities(output[0], len(CLASSES))
    alignment = feature_alignment(features[0], kernel, int(mobile.argmax()))
    results = {}
    for display, key in MODELS.items():
        if choice not in [display, 'Bandingkan keduanya']:
            continue
        try:
            model = load_model(key, (ART / f'{key}.keras').stat().st_mtime_ns)
            probs = mobile if key == 'mobilenetv2' else checked_probabilities(
                predict(model, arr), len(CLASSES))
            top = int(probs.argmax())
            reason = rejection_reason(key, probs[top], alignment)
            result = dict(probs=probs, top=top, alignment=alignment, reason=reason,
                          overlay=None, cam_note=None)
            if cam and not reason:
                try:
                    result['overlay'] = grad_cam(model, arr, top)
                except (RuntimeError, ValueError) as exc:
                    result['cam_note'] = str(exc)
            results[key] = result
        except Exception as exc:
            results[key] = {'error': str(exc)}
    return results


def grad_cam(model, arr, class_id):
    import tensorflow as tf
    cam_model = tf.keras.Model(model.inputs[0], [model.get_layer('cam_features').output, model.get_layer('logits').output])
    tensor = tf.convert_to_tensor(arr, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        feature, logits = cam_model(tensor, training=False)
        score = logits[:, class_id]
    gradients = tape.gradient(score, feature)
    if gradients is None:
        raise RuntimeError('Gradien tidak terhubung dengan fitur konvolusi.')
    weights = tf.reduce_mean(gradients, axis=(1,2))
    heat = tf.nn.relu(tf.reduce_sum(feature[0]*weights[0], axis=-1))
    maximum = float(tf.reduce_max(heat))
    if maximum < 1e-10:
        raise ValueError('Tidak ada aktivasi positif yang dapat divisualisasikan.')
    heat = np.asarray(heat/maximum)
    heat_img = Image.fromarray((heat*255).astype(np.uint8)).resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    h=np.asarray(heat_img,dtype=np.float32)/255
    # A red-to-yellow map emphasizes contribution, at alpha proportional to heat.
    red=np.ones_like(h); green=np.clip(2*h-0.5,0,1); blue=np.zeros_like(h)
    heat_rgb=np.stack([red,green,blue],axis=-1)*255
    alpha=(0.55*h)[...,None]
    overlay=np.clip(arr[0]*(1-alpha)+heat_rgb*alpha,0,255).astype(np.uint8)
    return Image.fromarray(overlay)


def empty_results():
    st.info('Model dan hasil evaluasi belum tersedia. Jalankan `python train.py --data-dir data` atau notebook training terlebih dahulu, lalu pindahkan hasil training ke folder `artifacts/`.')


EXAMPLES = ['cat', 'elephant', 'butterfly', 'cow', 'squirrel', 'dog', 'horse', 'sheep', 'chicken', 'spider']


def species_list():
    render_html('<div class="sample-head"><h2>Pilih foto contoh</h2></div>')
    cards=[]
    for c in EXAMPLES:
        label=INDONESIAN[c]
        cards.append(f'<a class="sample" href="?page=sample&amp;animal={c}" target="_self" aria-label="Coba klasifikasi {label.lower()}"><img src="app/static/animals/{c}.webp" alt="" loading="lazy" width="360" height="360"><span>{label}</span></a>')
    render_html('<section aria-label="Contoh hewan" class="prints">'+''.join(cards)+'</section>')
    st.caption('Foto contoh tersedia untuk demo. Jika ciri foto kurang cocok atau model kurang yakin, hasilnya ditampilkan sebagai Unknown.')


def home_hero():
    render_html(f"""<div class="cover">{nav('home')}<section class="stage">
<div class="copy"><h1>Hewan apa<br>ini, ya?</h1>
<p>Unggah foto atau pakai kamera untuk mengenali satu dari 10 jenis hewan.</p>
<div class="actions"><a class="upload" target="_self" href="?page=upload"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 15V3m-5 5 5-5 5 5M4 15v4q0 2 2 2h12q2 0 2-2v-4"/></svg>Unggah foto</a>
<a class="camera" href="?page=camera" target="_self"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7h4l2-3h6l2 3h4q1 0 1 2v9q0 2-2 2H4q-2 0-2-2V9q0-2 1-2Z"/><circle cx="12" cy="13" r="4"/></svg>Buka kamera</a></div></div>
<div class="portrait"><img src="app/static/hero.webp" alt="Anjing beagle memiringkan kepala di samping kucing yang mengangkat kaki depan" fetchpriority="high">
<svg class="rays" viewBox="0 0 88 84" aria-hidden="true"><path d="M13 56q22 1 35 8M36 15q12 17 25 32M78 9q-4 12-3 24" fill="none" stroke="currentColor" stroke-width="6" stroke-linecap="round"/></svg></div>
</section></div>""")
    if not ready():
        empty_results()
    species_list()


def help_page():
    page_head('Panduan foto','Untuk hasil yang lebih mudah dibaca, pilih satu hewan sebagai fokus foto.')
    st.markdown(f'''### Memilih foto
Pastikan wajah atau tubuh hewan terlihat jelas dan cukup terang. Hindari foto beberapa hewan sekaligus. Gunakan JPG, PNG, atau WebP hingga 10 MB.

### Mengambil gambar
Izinkan akses kamera di browser, arahkan ke hewan, lalu ambil foto. Jika kamera tidak tersedia, gunakan unggahan file.

### Membaca prediksi
Pilih **Bandingkan keduanya** untuk melihat hasil CNN dan MobileNetV2 pada foto yang sama. Persentase menyatakan probabilitas yang diberikan model. Skor tinggi tetap bisa salah, terutama untuk objek di luar sepuluh kelas.

### Mengapa hasilnya Unknown?
FaunaLens memeriksa kecocokan ciri visual dengan MobileNetV2 untuk semua pilihan model, termasuk CNN. Jika skor kemiripan di bawah {MIN_ALIGNMENT:.3f}, foto diberi hasil **Unknown**. Jika lolos, setiap model masih memerlukan skor minimum (CNN {MIN_CONFIDENCE["cnn"]:.0%}, MobileNetV2 {MIN_CONFIDENCE["mobilenetv2"]:.0%}).

Unknown berarti aplikasi belum bisa menentukan jenis hewan. Coba foto satu hewan dari jarak lebih dekat. Hewan yang dikenali bisa saja ditolak dan objek lain bisa saja lolos. Grafik dan Grad-CAM hanya muncul untuk hasil yang diterima. Angka evaluasi tetap berasal dari pengujian 10 kelas sebelum penyaringan.

### Melihat Grad-CAM
Warna hangat menandai area yang berkontribusi positif terhadap skor kelas teratas. Area itu bisa mencakup latar foto.''')
    render_html('<a class="action-link" target="_self" href="?page=home">Kembali ke beranda</a>')


def classify(page):
    sample=st.query_params.get('animal','')
    if page=='sample' and sample not in EXAMPLES:
        st.warning('Contoh ini tidak tersedia. Pilih foto lain di beranda.')
        return
    if not ready():
        empty_results()
        return
    render_html('<a class="back" target="_self" href="?page=home">← Kembali ke beranda</a>')
    st.title({'sample':'Prediksi foto contoh','upload':'Unggah foto','camera':'Buka kamera'}[page])
    left,right=st.columns([1,1.1],gap='large')
    image=None
    with left:
        if page=='sample':
            image=Image.open(STATIC/'animals'/f'{sample}.webp').convert('RGB')
            key_image=sample
            st.image(image,caption='Contoh ilustratif · '+INDONESIAN[sample],width='stretch')
        else:
            source=st.file_uploader('JPG, PNG, atau WebP hingga 10 MB',type=['jpg','jpeg','png','webp']) if page=='upload' else st.camera_input('Ambil foto')
            other=('camera','Pakai kamera') if page=='upload' else ('upload','Pilih file gambar')
            render_html(f'<a class="switch" href="?page={other[0]}" target="_self">{other[1]}</a>')
            key_image=None
            if source is not None:
                try:
                    content=source.getvalue()
                    if len(content)>10*1024*1024: raise ValueError('Ukuran maksimum 10 MB.')
                    key_image=hashlib.sha256(content).hexdigest()
                    with Image.open(BytesIO(content)) as decoded:
                        decoded=ImageOps.exif_transpose(decoded)
                        # Transparent PNG/WebP should display and infer the same RGB image.
                        if 'A' in decoded.getbands() or 'transparency' in decoded.info:
                            rgba=decoded.convert('RGBA')
                            image=Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB')
                        else:
                            image=decoded.convert('RGB')
                    st.image(image,caption='Foto yang akan diklasifikasikan',width='stretch')
                except (OSError,ValueError,Image.DecompressionBombError,UnidentifiedImageError) as exc:
                    image=None
                    st.error(f'Foto tidak dapat dibaca: {exc}')
        choice=st.radio('Model prediksi',['Bandingkan keduanya','CNN','MobileNetV2'],horizontal=True)
        cam=st.checkbox('Tampilkan Grad-CAM',value=True,help='Lihat bagian foto yang berkontribusi pada pilihan kelas model.')
        run=st.button('Klasifikasikan foto',disabled=image is None or not ready(),width='stretch',type='primary')
        if page=='sample' and st.session_state.get('sample_loaded') != sample:
            st.session_state['sample_loaded']=sample
            run=True
    signature=(key_image,choice,cam)
    if run and image is not None:
        arr=np.asarray(image.resize(IMAGE_SIZE,Image.Resampling.BILINEAR),dtype=np.float32)[None,...]
        st.session_state.pop('fl_prediction', None)
        try:
            with st.spinner('Memeriksa ciri foto dan hasil prediksi...'):
                results = identify(arr, choice, cam)
            st.session_state['fl_prediction'] = (signature, results)
        except Exception as exc:
            st.error(f'Pemeriksaan foto gagal. Coba lagi. Detail: {exc}')
            return
    with right:
        saved=st.session_state.get('fl_prediction')
        if image is not None and saved and saved[0]==signature:
            st.subheader('Hasil identifikasi')
            for display,key in MODELS.items():
                if key not in saved[1]:continue
                result=saved[1][key]
                st.markdown(f'#### {display}')
                if 'error' in result:
                    st.error(f'Prediksi {display} gagal: {result["error"]}')
                    continue
                probs=result['probs'];top=result['top']
                if result['reason']:
                    st.metric('Hasil', 'Unknown')
                    st.write(result['reason'])
                    with st.expander(f'Alasan hasil {display}'):
                        st.write(f'Skor kecocokan visual: {result["alignment"]:.3f} '
                                 f'(minimum {MIN_ALIGNMENT:.3f}). Skor ini bukan persentase.')
                        st.write(f'Skor kelas tertinggi {display}: {probs[top]:.1%} '
                                 f'(minimum {MIN_CONFIDENCE[key]:.0%}).')
                    continue
                st.metric(INDONESIAN[CLASSES[top]],f'{probs[top]:.1%}',help='Probabilitas model, bukan jaminan prediksi benar.')
                ranks=np.argsort(probs)[::-1]
                table=pd.DataFrame({'Hewan':[INDONESIAN[CLASSES[i]] for i in ranks],'Probabilitas':probs[ranks]})
                fig=px.bar(table,y='Hewan',x='Probabilitas',orientation='h',color_discrete_sequence=[MOSS if key=='mobilenetv2' else AMBER],text_auto='.1%')
                fig.update_yaxes(autorange='reversed');fig.update_xaxes(range=[0,1.14],tickformat='.0%')
                fig.update_traces(marker_line_width=0,textfont_color=PINE)
                st.plotly_chart(plot_layout(fig,325),width='stretch',key=f'prob_{key}')
                if probs[top]<0.6:st.warning('Probabilitas tertinggi rendah. Coba foto dengan subjek lebih jelas.')
                if result['overlay'] is not None:
                    st.image(result['overlay'],caption='Grad-CAM: area hangat berkontribusi positif terhadap skor kelas teratas.',width=260)
                elif result['cam_note']: st.info(result['cam_note'])
        elif image is not None:
            st.markdown("### Sebelum klasifikasi")
            st.write("Pilih satu model atau bandingkan keduanya. Aktifkan Grad-CAM untuk melihat bagian foto yang berkontribusi pada prediksi.")
        else:
            st.markdown("### Agar lebih mudah dikenali")
            st.write("Gunakan foto satu hewan yang cukup terang, dengan wajah atau tubuh yang terlihat jelas.")
        st.caption("Unknown berarti jenis hewan belum dapat ditentukan. Coba foto yang lebih dekat dan terang. Penyaringan memakai fitur MobileNetV2 untuk semua mode dan masih bisa keliru.")


def main():
    page=st.query_params.get('page','home')
    if page not in {'home','evaluation','dataset','help','upload','camera','sample'}:
        page='home'
    if page=='home':
        home_hero()
    elif page in ('evaluation','dataset'):
        st.html(STATIC / 'reports.css')
        try:
            (evaluate if page=='evaluation' else data_page)(nav)
        except (FileNotFoundError, KeyError, ValueError) as error:
            if isinstance(error, FileNotFoundError):
                detail = Path(error.filename).name
            else:
                detail = str(error)
            st.error(f'Data laporan belum lengkap atau tidak cocok. Periksa folder artifacts ({detail}).')
            render_html('<a class="back" target="_self" href="?page=home">← Kembali ke beranda</a>')
    else:
        render_html('<div class="top">'+nav(page)+'</div>')
        if page=='help': help_page()
        else: classify(page)
    footer()


if __name__=='__main__':
    main()
