"""Dashboard Streamlit cho Phần 4 - dự đoán và quản trị churn.

Chạy từ thư mục gốc:
    streamlit run app.py

Dashboard dùng đúng pipeline trong ``telco_prep.py``. Nếu artifact được tạo bởi
``python -m models.train_models`` thì sẽ nạp artifact đó; nếu chưa có, app tự
fit lại Random Forest đã được chọn trong báo cáo Phần 3.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import FunctionTransformer

import telco_prep as tp


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACT_PATH = ROOT / "models" / "churn.joblib"
THRESHOLD_FALLBACK = 0.296409
MODEL_PARAMS = {"max_depth": 12, "min_samples_leaf": 20, "n_estimators": 100}

LABELS = {"Yes": "Có", "No": "Không"}
SERVICE_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
]


def vi(value: object) -> str:
    """Đổi Yes/No cho nội dung hiển thị, giữ nguyên dữ liệu đầu vào cho model."""
    return LABELS.get(str(value), str(value))


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def load_bundle() -> dict:
    if ARTIFACT_PATH.exists():
        return joblib.load(ARTIFACT_PATH)

    # Fallback này tái lập đúng lựa chọn trong results/modeling/report.md.
    raw = tp.load_data(str(DATA_PATH))
    X_train, _, y_train, _ = tp.split_data(raw)
    model = RandomForestClassifier(random_state=tp.RANDOM_STATE, n_jobs=2, **MODEL_PARAMS)
    # make_pipeline("Random Forest", "full", ...) trong Phần 2 loại n_services
    # và tenure_group, vì đây là hai thuộc tính dẫn xuất không thuộc 16 cột gốc.
    excluded = set(tp.NUMERIC_COLS + tp.CATEGORICAL_COLS + tp.BINARY_PASSTHROUGH) - set(tp.FULL_INPUTS)
    pipeline = tp.with_model(model, drop_cols=excluded)
    pipeline.set_params(prepare=FunctionTransformer(tp.modeling_features, kw_args={"reduced": False}))
    pipeline.fit(X_train, y_train)
    return {
        "pipeline": pipeline,
        "threshold": THRESHOLD_FALLBACK,
        "input_columns": tp.FULL_INPUTS,
        "model": "Random Forest",
        "feature_set": "full",
    }


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return tp.load_data(str(DATA_PATH))


@st.cache_data(show_spinner="Đang chấm điểm dữ liệu...")
def score_all(_bundle: dict, raw: pd.DataFrame) -> pd.DataFrame:
    result = raw.copy()
    scored = tp.predict_churn(_bundle, result[_bundle["input_columns"]])
    result["churn_probability"] = scored["probability"].to_numpy()
    result["predicted_churn"] = scored["Churn"].to_numpy()
    return result


def metric_card(label: str, value: str, help_text: str = "") -> None:
    st.metric(label, value, help=help_text or None)


def risk_band(probability: float, threshold: float) -> tuple[str, str]:
    if probability >= max(threshold, 0.60):
        return "Rất cao", "#b91c1c"
    if probability >= threshold:
        return "Cao", "#d97706"
    if probability >= threshold * 0.6:
        return "Theo dõi", "#2563eb"
    return "Thấp", "#15803d"


def make_recommendations(customer: pd.Series, probability: float, threshold: float) -> list[str]:
    actions: list[str] = []
    if customer["Contract"] == "Month-to-month":
        actions.append("Ưu tiên mời chuyển sang hợp đồng 1 năm với ưu đãi có thời hạn.")
    if customer["PaymentMethod"] == "Electronic check":
        actions.append("Khuyến khích đăng ký autopay (bank transfer hoặc credit card) và tặng phí giao dịch kỳ đầu.")
    if customer["InternetService"] == "Fiber optic":
        actions.append("Kiểm tra chất lượng đường truyền và đề xuất gói hỗ trợ kỹ thuật chủ động.")
    if customer["TechSupport"] == "No" or customer["OnlineSecurity"] == "No":
        actions.append("Đề xuất gói TechSupport/OnlineSecurity dùng thử, kèm hướng dẫn kích hoạt.")
    if float(customer["tenure"]) <= 12:
        actions.append("Đưa vào chương trình chăm sóc 90 ngày đầu và khảo sát trải nghiệm sau lắp đặt.")
    if not actions:
        actions.append("Duy trì chăm sóc định kỳ và đề xuất ưu đãi trung thành phù hợp với mức sử dụng.")
    if probability < threshold:
        actions.append("Chưa cần chiến dịch giữ chân diện rộng; chỉ kích hoạt khi có tín hiệu hành vi mới.")
    return actions


def local_explanation(bundle: dict, customer: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Trả về đóng góp cục bộ; SHAP là phương pháp chính, fallback vẫn minh bạch."""
    pipeline = bundle["pipeline"]
    model = pipeline.named_steps["model"]
    transformed = pipeline[:-1].transform(customer)
    names = tp.feature_names(pipeline)
    try:
        import shap

        values = shap.TreeExplainer(model)(transformed).values
        if values.ndim == 3:
            values = values[0, :, 1]
        else:
            values = values[0]
        method = "SHAP (đóng góp vào xác suất churn)"
    except Exception:
        # Không làm mất chức năng dự đoán nếu SHAP không tương thích phiên bản.
        values = np.asarray(transformed[0]).ravel() * model.feature_importances_
        method = "Đóng góp xấp xỉ (SHAP chưa khả dụng trong môi trường này)"
    table = pd.DataFrame({"feature": names, "contribution": values})
    return table.iloc[table["contribution"].abs().argsort()[::-1]].head(10), method


def overview_page(bundle: dict, scored: pd.DataFrame) -> None:
    st.title("Theo dõi khách hàng có nguy cơ rời mạng")
    st.caption("Tổng quan nhanh để biết quy mô rủi ro và nhóm cần liên hệ trước")
    threshold = float(bundle["threshold"])
    churn_rate = scored["Churn"].eq("Yes").mean()
    flagged = scored["predicted_churn"].mean()
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Tổng khách hàng", f"{len(scored):,}")
    with c2: metric_card("Churn thực tế", f"{churn_rate:.1%}")
    with c3: metric_card("Đang được cảnh báo", f"{flagged:.1%}", f"Ngưỡng: {threshold:.3f}")

    st.subheader("Tỷ lệ churn theo loại hợp đồng")
    by_contract = scored.groupby("Contract", as_index=False).agg(
        churn_rate=("Churn", lambda x: (x == "Yes").mean()))
    by_contract["contract_label"] = by_contract["Contract"].replace({"Month-to-month": "Theo tháng", "One year": "1 năm", "Two year": "2 năm"})
    chart = px.bar(by_contract, x="contract_label", y="churn_rate", text="churn_rate",
                   labels={"contract_label": "Hợp đồng", "churn_rate": "Tỷ lệ churn"}, color="churn_rate", color_continuous_scale="Reds")
    chart.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    chart.update_yaxes(tickformat=".0%", range=[0, max(.5, by_contract.churn_rate.max() * 1.2)])
    chart.update_layout(coloraxis_showscale=False, height=300, margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Top khách hàng cần liên hệ")
    action = scored[scored["predicted_churn"].eq(1)].copy()
    action["Mức rủi ro"] = action["churn_probability"].map(lambda p: risk_band(p, threshold)[0])
    show_cols = ["customerID", "Contract", "InternetService", "PaymentMethod", "churn_probability", "Mức rủi ro"]
    st.dataframe(action.sort_values("churn_probability", ascending=False)[show_cols].head(10), hide_index=True,
                 column_config={"churn_probability": st.column_config.ProgressColumn("Xác suất churn", min_value=0, max_value=1, format="%.1f%%")})


def prediction_page(bundle: dict) -> None:
    st.title("Dự đoán một khách hàng")
    st.write("Nhập đúng thông tin hiện tại của khách hàng. Các phép làm sạch, tạo thuộc tính và mã hóa được thực hiện trong pipeline dùng chung.")
    with st.form("customer_form"):
        a, b, c = st.columns(3)
        with a:
            tenure = st.number_input("Thời gian sử dụng (tháng)", min_value=0, max_value=100, value=12, step=1)
            monthly = st.number_input("Cước tháng", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
            senior = st.selectbox("Khách hàng cao tuổi", [0, 1], format_func=lambda x: "Có" if x else "Không")
            partner = st.selectbox("Có bạn đời", ["Yes", "No"], format_func=vi)
            dependents = st.selectbox("Có người phụ thuộc", ["Yes", "No"], format_func=vi)
        with b:
            internet = st.selectbox("Dịch vụ Internet", ["DSL", "Fiber optic", "No"])
            contract = st.selectbox("Loại hợp đồng", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Phương thức thanh toán", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            multiple = st.selectbox("Nhiều đường dây", ["Yes", "No"], format_func=vi)
            paperless = st.selectbox("Thanh toán không giấy", ["Yes", "No"], format_func=vi)
        with c:
            service_values = {col: st.selectbox(col, ["Yes", "No"], format_func=vi) for col in SERVICE_COLS}
        submitted = st.form_submit_button("Phân tích rủi ro", type="primary", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([{
            "tenure": tenure, "MonthlyCharges": monthly, "SeniorCitizen": senior,
            "Partner": partner, "Dependents": dependents, "MultipleLines": multiple,
            "InternetService": internet, "Contract": contract, "PaymentMethod": payment,
            "PaperlessBilling": paperless, **service_values,
        }], columns=bundle["input_columns"])
        try:
            result = tp.predict_churn(bundle, customer).iloc[0]
        except Exception as exc:
            st.error(f"Không thể dự đoán: {exc}")
            return
        probability, threshold = float(result["probability"]), float(bundle["threshold"])
        band, color = risk_band(probability, threshold)
        st.divider()
        left, right = st.columns([1, 2])
        with left:
            st.metric("Xác suất rời mạng", f"{probability:.1%}")
            st.markdown(f"### <span style='color:{color}'>{band}</span>", unsafe_allow_html=True)
            st.caption(f"Ngưỡng kích hoạt chiến dịch: {threshold:.3f}")
        with right:
            gauge = go.Figure(go.Indicator(mode="gauge+number", value=probability * 100,
                number={"suffix": "%"}, gauge={"axis": {"range": [0, 100]}, "threshold": {"line": {"color": "#dc2626", "width": 3}, "value": threshold * 100},
                "steps": [{"range": [0, threshold * 100], "color": "#dcfce7"}, {"range": [threshold * 100, 100], "color": "#fee2e2"}]}))
            gauge.update_layout(height=220, margin=dict(t=15, b=0, l=25, r=25))
            st.plotly_chart(gauge, use_container_width=True)
        st.subheader("Giải thích dự đoán")
        try:
            explanation, method = local_explanation(bundle, customer)
            explanation["tác động"] = np.where(explanation["contribution"] >= 0, "Tăng rủi ro", "Giảm rủi ro")
            explanation["feature"] = explanation["feature"].str.replace("_", " · ", regex=False)
            fig = px.bar(explanation.sort_values("contribution"), x="contribution", y="feature", color="tác động",
                         color_discrete_map={"Tăng rủi ro": "#dc2626", "Giảm rủi ro": "#16a34a"}, orientation="h",
                         labels={"contribution": "Đóng góp", "feature": "Đặc trưng", "tác động": ""})
            fig.update_layout(height=380, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(method)
        except Exception as exc:
            st.info(f"Chưa hiển thị được giải thích cục bộ: {exc}")
        st.subheader("Đề xuất chăm sóc")
        for item in make_recommendations(customer.iloc[0], probability, threshold):
            st.markdown(f"- {item}")


def main() -> None:
    st.set_page_config(page_title="Telco Customer Churn", page_icon="📉", layout="wide")
    st.sidebar.title("Telco Customer Churn")
    st.sidebar.caption("Streamlit Dashboard")
    bundle = load_bundle()
    raw = load_raw()
    scored = score_all(bundle, raw)
    page = st.sidebar.radio("Điều hướng", ["Tổng quan", "Dự đoán cá nhân"])
    st.sidebar.divider()
    st.sidebar.caption(f"Mô hình: {bundle.get('model', 'Random Forest')}\n\nNgưỡng: {bundle['threshold']:.6f}\n\nDữ liệu: {len(raw):,} khách")
    if page == "Tổng quan": overview_page(bundle, scored)
    elif page == "Dự đoán cá nhân": prediction_page(bundle)
    else: prediction_page(bundle)


if __name__ == "__main__":
    main()
