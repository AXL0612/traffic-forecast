import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Forecast AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.main { background: #0d1117; }

.stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 100%); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b22 !important;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* Title banner */
.hero-banner {
    background: linear-gradient(90deg, #1f6feb22, #388bfd11);
    border: 1px solid #388bfd44;
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
}
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    color: #e6edf3;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-sub {
    font-size: 0.95rem;
    color: #8b949e;
    margin: 6px 0 0;
}

/* Result card */
.result-card {
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 16px;
    border: 1.5px solid;
}
.result-clear   { background:#0d261e; border-color:#2ea043; }
.result-medium  { background:#0c1e35; border-color:#388bfd; }
.result-congest { background:#2d1e00; border-color:#d29922; }
.result-grid    { background:#2d0d0d; border-color:#f85149; }

.result-label  { font-size:0.75rem; text-transform:uppercase; letter-spacing:0.1em; color:#8b949e; margin-bottom:4px; }
.result-class  { font-size:2rem; font-weight:700; margin:0; }
.result-desc   { font-size:0.9rem; color:#8b949e; margin-top:8px; }

/* Feature card */
.feat-card {
    background:#161b22;
    border:1px solid #30363d;
    border-radius:12px;
    padding:16px 20px;
    margin-bottom:10px;
}

/* Metric pill */
.metric-pill {
    display:inline-block;
    background:#21262d;
    border:1px solid #30363d;
    border-radius:999px;
    padding:4px 14px;
    font-size:0.8rem;
    color:#8b949e;
}

/* Input vector row */
.vec-row {
    display:flex;
    justify-content:space-between;
    padding:6px 0;
    border-bottom:1px solid #21262d;
    font-size:0.85rem;
}
.vec-val { color:#58a6ff; font-weight:600; font-family:monospace; }
</style>
""", unsafe_allow_html=True)

# ─── Synthetic training data + model (cached) ──────────────────────────────────
@st.cache_resource
def train_model():
    np.random.seed(42)
    N = 2000
    hour       = np.random.randint(0, 24, N)
    day_type   = np.random.choice([0,1,2], N, p=[0.71,0.22,0.07])
    weather    = np.random.choice([0,1,2], N, p=[0.60,0.30,0.10])
    vehicles   = np.random.randint(0, 121, N)
    incident   = np.random.choice([0,1], N, p=[0.85,0.15])
    infra      = np.random.choice([0,1], N, p=[0.80,0.20])

    # Heuristic labels
    score = (
        np.where((hour >= 7) & (hour <= 9), 2, 0) +
        np.where((hour >= 17) & (hour <= 19), 2, 0) +
        (vehicles / 30).astype(int) +
        incident * 2 +
        infra * 1 +
        weather * 1 +
        np.where(day_type == 1, -1, 0) +
        np.where(day_type == 2, -2, 0)
    )
    score = np.clip(score, 0, None)
    labels = pd.cut(score, bins=[-1,1,3,5,100], labels=[0,1,2,3]).astype(int)

    X = np.column_stack([hour, day_type, weather, vehicles, incident, infra])
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    clf = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation='relu',
        max_iter=500,
        random_state=42,
        learning_rate_init=0.01
    )
    clf.fit(X_scaled, labels)
    return clf, scaler

clf, scaler = train_model()

# ─── Class metadata ───────────────────────────────────────────────────────────
CLASSES = {
    0: {"name": "Clear",     "vn": "Thông thoáng",     "icon": "🟢", "css": "result-clear",   "color": "#2ea043"},
    1: {"name": "Medium",    "vn": "Mật độ trung bình", "icon": "🔵", "css": "result-medium",  "color": "#388bfd"},
    2: {"name": "Congested", "vn": "Ùn tắc",            "icon": "🟠", "css": "result-congest", "color": "#d29922"},
    3: {"name": "Gridlock",  "vn": "Kẹt cứng",          "icon": "🔴", "css": "result-grid",    "color": "#f85149"},
}
DESC = {
    0: "Giao thông lưu thông tốt, không có ùn tắc. Tốc độ di chuyển bình thường.",
    1: "Mật độ xe ở mức trung bình. Có thể chậm nhẹ tại các nút giao.",
    2: "Ùn tắc rõ rệt. Tốc độ giảm đáng kể, nên cân nhắc tuyến đường thay thế.",
    3: "Tắc nghẽn nghiêm trọng — kẹt cứng. Hạn chế ra đường nếu không cần thiết.",
}

# ─── Sidebar: Inputs ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Thông số đầu vào")
    st.markdown("---")

    st.markdown("**🕐 Khung giờ trong ngày**")
    hour = st.slider("Giờ (0–23h)", 0, 23, 8, format="%dh")

    st.markdown("**📅 Loại ngày**")
    day_type_label = st.selectbox("Chọn loại ngày", ["Ngày thường", "Cuối tuần", "Ngày lễ"])
    day_type = ["Ngày thường", "Cuối tuần", "Ngày lễ"].index(day_type_label)

    st.markdown("**🌤️ Điều kiện thời tiết**")
    weather_label = st.selectbox("Chọn thời tiết", ["☀️ Nắng", "🌧️ Mưa", "🌫️ Sương mù"])
    weather = ["☀️ Nắng", "🌧️ Mưa", "🌫️ Sương mù"].index(weather_label)

    st.markdown("**🚗 Số lượng xe trung bình / phút**")
    vehicles = st.slider("Xe/phút", 0, 120, 40)

    st.markdown("**⚠️ Sự cố giao thông**")
    incident_label = st.radio("Tình trạng sự cố", ["✅ Không có tai nạn", "🚨 Có tai nạn"])
    incident = 0 if "Không" in incident_label else 1

    st.markdown("**🛣️ Tình trạng hạ tầng**")
    infra_label = st.radio("Tình trạng đường", ["🟢 Đường tốt", "🚧 Đang thi công"])
    infra = 0 if "tốt" in infra_label else 1

    st.markdown("---")
    predict_btn = st.button("🚦 DỰ BÁO NGAY", type="primary", use_container_width=True)

# ─── Main panel ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <p class="hero-title">🚦 Traffic Forecast AI</p>
  <p class="hero-sub">Dự báo mức độ giao thông sử dụng mô hình Multi-layer Perceptron (MLP) • 6 đầu vào • 4 lớp phân loại</p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_predict, tab_model, tab_data, tab_about = st.tabs([
    "🎯 Dự báo", "🧠 Mô hình MLP", "📊 Phân tích dữ liệu", "📖 Hướng dẫn"
])

# ══════════════════════════════════════════════════════════════════════
# TAB 1: DỰ BÁO
# ══════════════════════════════════════════════════════════════════════
with tab_predict:
    raw = np.array([[hour, day_type, weather, vehicles, incident, infra]])
    X_scaled = scaler.transform(raw)
    proba = clf.predict_proba(X_scaled)[0]
    pred = int(np.argmax(proba))
    cls = CLASSES[pred]

    col_res, col_vec = st.columns([3, 2])

    with col_res:
        st.markdown(f"""
        <div class="result-card {cls['css']}">
          <div class="result-label">Kết quả dự báo — Output Class</div>
          <p class="result-class" style="color:{cls['color']}">{cls['icon']} {cls['name']} <span style="font-size:1.2rem;color:#8b949e">— {cls['vn']}</span></p>
          <p class="result-desc">{DESC[pred]}</p>
        </div>
        """, unsafe_allow_html=True)

        # Probability bar chart
        fig_bar = go.Figure(go.Bar(
            x=[CLASSES[i]["name"] for i in range(4)],
            y=[round(p * 100, 1) for p in proba],
            marker_color=[CLASSES[i]["color"] for i in range(4)],
            marker_line_width=0,
            text=[f"{round(p*100,1)}%" for p in proba],
            textposition="outside",
        ))
        fig_bar.update_layout(
            title="Phân phối xác suất (Softmax Output)",
            plot_bgcolor="#161b22",
            paper_bgcolor="#161b22",
            font_color="#e6edf3",
            font_family="Space Grotesk",
            yaxis=dict(range=[0, 105], title="Xác suất (%)", gridcolor="#21262d"),
            xaxis=dict(title="Class", gridcolor="#21262d"),
            showlegend=False,
            title_font_size=14,
            margin=dict(t=48, b=40, l=40, r=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_vec:
        st.markdown("#### 📐 Vector đầu vào")
        feat_names  = ["x₁ Khung giờ", "x₂ Loại ngày", "x₃ Thời tiết", "x₄ Số xe/phút", "x₅ Sự cố", "x₆ Hạ tầng"]
        feat_raw    = [hour, day_type, weather, vehicles, incident, infra]
        feat_scaled = X_scaled[0]

        for name, raw_v, scaled_v in zip(feat_names, feat_raw, feat_scaled):
            st.markdown(f"""
            <div class="vec-row">
              <span style="color:#8b949e">{name}</span>
              <span>
                <span style="color:#8b949e;font-size:0.8rem">{raw_v} →</span>
                <span class="vec-val"> {scaled_v:.4f}</span>
              </span>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(float(np.max(proba)) * 100, 1),
            title={"text": "Confidence (%)", "font": {"color": "#e6edf3", "size": 14}},
            number={"suffix": "%", "font": {"color": cls["color"], "size": 28}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#8b949e"},
                "bar": {"color": cls["color"]},
                "bgcolor": "#21262d",
                "bordercolor": "#30363d",
                "steps": [
                    {"range": [0, 50],  "color": "#21262d"},
                    {"range": [50, 80], "color": "#1c2128"},
                    {"range": [80, 100],"color": "#161b22"},
                ],
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#161b22",
            font_color="#e6edf3",
            height=220,
            margin=dict(t=40, b=10, l=20, r=20),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Hourly context hint
        peak = ""
        if 7 <= hour <= 9:   peak = "⚠️ Giờ cao điểm sáng"
        elif 17 <= hour <= 19: peak = "⚠️ Giờ cao điểm chiều"
        elif 22 <= hour or hour <= 5: peak = "🌙 Khung giờ thấp điểm"
        if peak:
            st.info(peak)

# ══════════════════════════════════════════════════════════════════════
# TAB 2: MÔ HÌNH MLP
# ══════════════════════════════════════════════════════════════════════
with tab_model:
    st.markdown("### 🧠 Kiến trúc Multi-layer Perceptron")

    col_arch, col_info = st.columns([3, 2])

    with col_arch:
        # Draw MLP architecture as Sankey / custom scatter
        layers = [6, 16, 8, 4]
        layer_names = ["Input (6)", "Hidden 1 (16)", "Hidden 2 (8)", "Output (4)"]
        node_x, node_y, node_text, node_color = [], [], [], []
        edge_x, edge_y = [], []

        positions = []
        for li, n in enumerate(layers):
            ys = np.linspace(0.05, 0.95, n)
            for yi in ys:
                node_x.append(li / (len(layers) - 1))
                node_y.append(float(yi))
                positions.append((li / (len(layers) - 1), float(yi)))
        # Colors
        input_c  = ["#388bfd"] * 6
        hidden_c = ["#58a6ff"] * 16 + ["#79c0ff"] * 8
        output_c = [CLASSES[i]["color"] for i in range(4)]
        node_color = input_c + hidden_c + output_c

        # Labels
        for i in range(6):   node_text.append(f"x{i+1}")
        for i in range(16):  node_text.append(f"h1_{i+1}")
        for i in range(8):   node_text.append(f"h2_{i+1}")
        for i, cls in CLASSES.items(): node_text.append(cls["name"])

        fig_arch = go.Figure()
        # Edges (draw a subset for clarity)
        cum = [0]
        for n in layers: cum.append(cum[-1] + n)

        def draw_edges(l1_start, l1_n, l2_start, l2_n, step=2):
            for i in range(0, l1_n, step):
                for j in range(0, l2_n, step):
                    px1 = positions[l1_start + i][0]
                    py1 = positions[l1_start + i][1]
                    px2 = positions[l2_start + j][0]
                    py2 = positions[l2_start + j][1]
                    edge_x.extend([px1, px2, None])
                    edge_y.extend([py1, py2, None])

        draw_edges(0, 6, 6, 16, step=2)
        draw_edges(6, 16, 22, 8, step=3)
        draw_edges(22, 8, 30, 4, step=2)

        fig_arch.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(color="#30363d", width=0.5),
            hoverinfo="none", showlegend=False
        ))
        fig_arch.add_trace(go.Scatter(
            x=node_x, y=node_y, mode="markers+text",
            marker=dict(size=10, color=node_color, line=dict(width=1, color="#0d1117")),
            text=node_text,
            textposition="middle right",
            textfont=dict(size=9, color="#8b949e"),
            hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ))
        for i, name in enumerate(layer_names):
            fig_arch.add_annotation(
                x=i / (len(layers) - 1), y=-0.06,
                text=name, showarrow=False,
                font=dict(size=11, color="#e6edf3", family="Space Grotesk"),
                xref="x", yref="y"
            )
        fig_arch.update_layout(
            plot_bgcolor="#161b22", paper_bgcolor="#161b22",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.1, 1.2]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.1, 1.05]),
            margin=dict(t=20, b=50, l=10, r=10),
            height=420,
        )
        st.plotly_chart(fig_arch, use_container_width=True)

    with col_info:
        st.markdown("#### Thông số mô hình")
        info_data = {
            "Thông số": ["Loại mô hình", "Hidden layers", "Neurons (H1)", "Neurons (H2)", "Activation", "Optimizer", "Chuẩn hóa input", "Output activation", "Số class đầu ra", "Số features đầu vào"],
            "Giá trị": ["MLP Classifier", "2 lớp ẩn", "16 neurons", "8 neurons", "ReLU", "Adam", "MinMaxScaler [0,1]", "Softmax", "4 classes", "6 features"]
        }
        st.dataframe(pd.DataFrame(info_data), hide_index=True, use_container_width=True)

        st.markdown("#### Pipeline chuẩn hóa")
        st.code("""
# Chuẩn hóa 6 features về [0, 1]
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# X gồm: [hour, day_type, weather,
#          vehicles, incident, infra]
        """, language="python")

# ══════════════════════════════════════════════════════════════════════
# TAB 3: PHÂN TÍCH DỮ LIỆU
# ══════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown("### 📊 Phân tích phân phối dữ liệu huấn luyện")

    @st.cache_data
    def gen_sample_data():
        np.random.seed(42)
        N = 500
        hours = np.random.randint(0, 24, N)
        vehicles = np.random.randint(0, 121, N)
        incidents = np.random.choice([0,1], N, p=[0.85,0.15])
        weather = np.random.choice([0,1,2], N, p=[0.60,0.30,0.10])
        infra = np.random.choice([0,1], N, p=[0.80,0.20])
        day_type = np.random.choice([0,1,2], N, p=[0.71,0.22,0.07])
        X = np.column_stack([hours, day_type, weather, vehicles, incidents, infra])
        X_sc = scaler.transform(X)
        probs = clf.predict_proba(X_sc)
        preds = np.argmax(probs, axis=1)
        return pd.DataFrame({
            "Giờ": hours, "Loại ngày": day_type,
            "Thời tiết": weather, "Xe/phút": vehicles,
            "Sự cố": incidents, "Hạ tầng": infra,
            "Class": preds,
            "Class_name": [CLASSES[p]["name"] for p in preds]
        })

    df = gen_sample_data()

    col1, col2 = st.columns(2)

    with col1:
        # Hourly distribution
        hourly = df.groupby(["Giờ","Class_name"]).size().reset_index(name="count")
        fig_h = px.bar(hourly, x="Giờ", y="count", color="Class_name",
                       color_discrete_map={c["name"]: c["color"] for c in CLASSES.values()},
                       title="Phân phối dự báo theo khung giờ",
                       labels={"count": "Số mẫu", "Class_name": "Class"})
        fig_h.update_layout(plot_bgcolor="#161b22", paper_bgcolor="#161b22",
                            font_color="#e6edf3", font_family="Space Grotesk",
                            legend_title_text="Class",
                            xaxis=dict(gridcolor="#21262d"),
                            yaxis=dict(gridcolor="#21262d"),
                            margin=dict(t=48, b=30))
        st.plotly_chart(fig_h, use_container_width=True)

    with col2:
        # Class distribution pie
        pie_data = df["Class_name"].value_counts().reset_index()
        pie_data.columns = ["Class", "count"]
        fig_p = px.pie(pie_data, names="Class", values="count",
                       color="Class",
                       color_discrete_map={c["name"]: c["color"] for c in CLASSES.values()},
                       title="Tỷ lệ phân phối 4 classes",
                       hole=0.4)
        fig_p.update_layout(plot_bgcolor="#161b22", paper_bgcolor="#161b22",
                            font_color="#e6edf3", font_family="Space Grotesk",
                            margin=dict(t=48, b=30))
        st.plotly_chart(fig_p, use_container_width=True)

    # Vehicles vs Class scatter
    fig_sc = px.scatter(df, x="Giờ", y="Xe/phút", color="Class_name",
                        color_discrete_map={c["name"]: c["color"] for c in CLASSES.values()},
                        opacity=0.6, title="Tương quan: Giờ × Số xe/phút → Class",
                        labels={"Xe/phút": "Số xe / phút", "Class_name": "Class"})
    fig_sc.update_layout(plot_bgcolor="#161b22", paper_bgcolor="#161b22",
                         font_color="#e6edf3", font_family="Space Grotesk",
                         xaxis=dict(gridcolor="#21262d"),
                         yaxis=dict(gridcolor="#21262d"),
                         margin=dict(t=48, b=30))
    st.plotly_chart(fig_sc, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════
# TAB 4: HƯỚNG DẪN
# ══════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("### 📖 Hướng dẫn sử dụng & Thông tin mô hình")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
#### 🎯 6 Đặc trưng đầu vào (Input Features)

| # | Feature | Giá trị | Chuẩn hóa |
|---|---------|---------|-----------|
| x₁ | Khung giờ | 0–23h | ÷ 23 |
| x₂ | Loại ngày | 0/1/2 | ÷ 2 |
| x₃ | Thời tiết | 0/1/2 | ÷ 2 |
| x₄ | Số xe/phút | 0–120 | ÷ 120 |
| x₅ | Sự cố | 0 hoặc 1 | giữ nguyên |
| x₆ | Hạ tầng | 0 hoặc 1 | giữ nguyên |

#### 🚦 4 Classes đầu ra (Output Classes)

| Class | Tên | Mô tả |
|-------|-----|-------|
| 0 | 🟢 Clear | Thông thoáng |
| 1 | 🔵 Medium | Mật độ trung bình |
| 2 | 🟠 Congested | Ùn tắc |
| 3 | 🔴 Gridlock | Kẹt cứng nghiêm trọng |
        """)

    with col_b:
        st.markdown("""
#### 🧠 Cách sử dụng

1. **Điều chỉnh đầu vào** ở thanh sidebar bên trái
2. Nhấn nút **🚦 DỰ BÁO NGAY** hoặc thay đổi slider để cập nhật tức thì
3. Xem kết quả tại tab **Dự báo**: class dự báo, xác suất Softmax, vector đầu vào đã chuẩn hóa
4. Khám phá tab **Mô hình MLP** để hiểu kiến trúc mạng nơ-ron
5. Tab **Phân tích dữ liệu** hiển thị phân phối dữ liệu huấn luyện

#### 📦 Thư viện sử dụng

- `streamlit` — giao diện web
- `scikit-learn` — mô hình MLP
- `plotly` — biểu đồ tương tác
- `numpy`, `pandas` — xử lý dữ liệu
        """)

    st.markdown("---")
    st.markdown(
        "<center style='color:#8b949e;font-size:0.8rem'>Traffic Forecast AI • MLP Perceptron Demo • Built with Streamlit</center>",
        unsafe_allow_html=True
    )
