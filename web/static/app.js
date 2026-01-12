const content = document.getElementById("section-content");
const menuItems = document.querySelectorAll(".sidebar li");

// ================= SCORE-CAM REGIONS =================
let scorecamRegions = [];
let scorecamGridSize = 8; 
let selectedRegion = null;


function loadSection(name) {
    fetch(`sections/${name}.html`)
        .then(res => res.text())
        .then(html => content.innerHTML = html);
}

menuItems.forEach(item => {
    item.onclick = () => {
        menuItems.forEach(i => i.classList.remove("active"));
        item.classList.add("active");
        loadSection(item.dataset.section);
    };
});

loadSection("theory");

async function predict() {
    const fileInput = document.getElementById("fileInput");
    const model = document.getElementById("modelSelect").value;
    const resultDiv = document.getElementById("result");

    console.log("model_name gửi lên =", model);
    
    if (!fileInput.files.length) {
        alert("Vui lòng chọn ảnh");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("model_name", model);

    resultDiv.innerHTML = "⏳ Đang phân tích ảnh...";

    try {
        const res = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await res.json();

        // ✅ lưu regions từ Score-CAM
        scorecamRegions = data.regions || [];
        console.log("Score-CAM regions:", scorecamRegions);

        if (!res.ok) {
            resultDiv.innerHTML = "❌ Lỗi: " + (data.detail || "Server error");
            return;
        }

        let html = `
            <h3>Kết quả dự đoán</h3>
            <p>
                <b>Nhãn:</b> ${data.pred_label}<br>
                <b>Độ tin cậy:</b> ${(data.pred_conf * 100).toFixed(1)}%
            </p>
        `;

        // CNN → Grad-CAM
        if (data.gradcam_base64) {
            html += `
                <h4>Grad-CAM</h4>
                <img src="data:image/png;base64,${data.gradcam_base64}" width="300">
            `;
        }

        // ResNet50 → Score-CAM
        if (data.scorecam_base64) {
            html += `
                <h4>Score-CAM – Phân tích vùng ảnh hưởng</h4>

                <div style="
                    display:flex;
                    gap:20px;
                    align-items:flex-start;
                    margin-top:10px;
                ">

                    <!-- ẢNH GỐC -->
                    <div style="text-align:center;">
                        <div style="font-weight:600; margin-bottom:6px;">
                            Ảnh gốc
                        </div>
                        <img
                            src="${URL.createObjectURL(fileInput.files[0])}"
                            width="260"
                            style="border-radius:8px; border:1px solid #ddd;"
                        >
                    </div>

                    <!-- SCORE-CAM -->
                    <div style="text-align:center;">
                        <div style="font-weight:600; margin-bottom:6px;">
                            Score-CAM (click chọn vùng)
                        </div>

                        <div id="scorecam-container"
                            style="position:relative; display:inline-block;">

                            <img 
                                id="scorecam-img"
                                src="data:image/png;base64,${data.scorecam_base64}"
                                width="260"
                                style="border-radius:8px;"
                            >

                            <div id="scorecam-highlight"
                                 style="
                                    position:absolute;
                                    border:2px solid red;
                                    background:rgba(255,0,0,0.15);
                                    display:none;
                                    pointer-events:none;
                                 ">
                            </div>

                            <div id="scorecam-tooltip"
                                style="
                                    position:absolute;
                                    display:none;
                                    background:rgba(0,0,0,0.75);
                                    color:white;
                                    padding:4px 8px;
                                    font-size:12px;
                                    border-radius:4px;
                                    pointer-events:none;
                                ">
                            </div>
                        </div>
                    </div>

                </div> 
            `;
        }

        resultDiv.innerHTML = html;
        loadDiseaseInfo(data.pred_label);

    } catch (err) {
        resultDiv.innerHTML = "❌ Không kết nối được server";
    }
}

// ================= IMAGE GALLERY =================
function changeImage(el) {
    const mainImage = document.getElementById("mainImage");
    if (!mainImage) return;

    mainImage.src = el.src;

    document.querySelectorAll(".thumb").forEach(t => {
        t.classList.remove("active");
    });

    el.classList.add("active");
}

document.addEventListener("mousemove", function (e) {
    const img = document.getElementById("scorecam-img");
    const tooltip = document.getElementById("scorecam-tooltip");

    if (!img || !tooltip || scorecamRegions.length === 0) return;

    const rect = img.getBoundingClientRect();

    // Kiểm tra chuột có nằm trong ảnh không
    if (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
    ) {
        tooltip.style.display = "none";
        return;
    }

    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const cellW = rect.width / scorecamGridSize;
    const cellH = rect.height / scorecamGridSize;

    const col = Math.floor(x / cellW);
    const row = Math.floor(y / cellH);

    const region = scorecamRegions.find(
        r => r.row === row && r.col === col
    );

    if (region) {
        tooltip.innerHTML = `Đóng góp: ${(region.score * 100).toFixed(2)}%`;
        tooltip.style.left = `${x + 10}px`;
        tooltip.style.top = `${y + 10}px`;
        tooltip.style.display = "block";
    } else {
        tooltip.style.display = "none";
    }
});

document.addEventListener("click", function (e) {
    const img = document.getElementById("scorecam-img");
    const highlight = document.getElementById("scorecam-highlight");

    if (!img || !highlight || scorecamRegions.length === 0) return;

    const rect = img.getBoundingClientRect();

    if (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
    ) return;

    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const cellW = rect.width / scorecamGridSize;
    const cellH = rect.height / scorecamGridSize;

    const col = Math.floor(x / cellW);
    const row = Math.floor(y / cellH);

    const region = scorecamRegions.find(
        r => r.row === row && r.col === col
    );

    if (!region) return;

    selectedRegion = region;

    // vẽ highlight
    highlight.style.left = `${col * cellW}px`;
    highlight.style.top = `${row * cellH}px`;
    highlight.style.width = `${cellW}px`;
    highlight.style.height = `${cellH}px`;
    highlight.style.display = "block";

    console.log("Selected region:", region);
});

async function loadDiseaseInfo(label) {
    const infoDiv = document.getElementById("diseaseInfo");

    if (!infoDiv) return;

    try {
        const res = await fetch(`/static/data/disease_info/${label}.html`);

        if (!res.ok) {
            infoDiv.innerHTML = "<p>⚠️ Chưa có thông tin cho bệnh này</p>";
            return;
        }

        const html = await res.text();
        infoDiv.innerHTML = html;

    } catch (err) {
        infoDiv.innerHTML = "<p>❌ Không tải được thông tin bệnh</p>";
    }
}