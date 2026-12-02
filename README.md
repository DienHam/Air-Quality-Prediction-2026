đọc phát biết cài luôn

## 🛠️ Technologies

- React
- Vite
- JavaScript
- React Leaflet
- Leaflet
- Recharts
- Open-Meteo Air Quality API
- CSS

## 📋 Requirements

Trước khi chạy project, cần cài:

- **Node.js**
- **npm**
- Git

Kiểm tra phiên bản:

```bash
node -v
npm -v
git --version
```

Khuyến nghị sử dụng Node.js phiên bản LTS.

## 🚀 Installation

### 1. Clone repository

```bash
git clone <REPOSITORY_URL>
```

Ví dụ:

```bash
git clone https://github.com/DienHam/Air-Quality-Prediction-2026.git
```

Di chuyển vào thư mục project:

```bash
cd Air-Quality-Prediction-2026
```

Nếu project nằm trong một branch cụ thể:

```bash
git checkout dashboard_test
```

Hoặc nếu branch chưa được tải về local:

```bash
git fetch origin
git checkout -b dashboard_test origin/dashboard_test
```

### 2. Cài dependencies

Không cần tự cài React, Vite hay các thư viện khác từng cái một.

Chỉ cần:

```bash
npm install
```

npm sẽ đọc `package.json` và tự động cài các dependencies cần thiết.

Sau khi cài đặt, thư mục `node_modules/` sẽ được tạo tự động.

### 3. Chạy project

```bash
npm run dev
```

Terminal sẽ hiển thị địa chỉ local, ví dụ:

```text
Local: http://localhost:5173/
```

Mở địa chỉ đó trên trình duyệt.

## 🔄 Development

Sau khi chạy:

```bash
npm run dev
```

có thể tiếp tục chỉnh sửa code trong VS Code.

Vite hỗ trợ **Hot Module Replacement (HMR)**, vì vậy khi lưu file:

```text
VS Code
   ↓
Ctrl + S
   ↓
Vite phát hiện thay đổi
   ↓
Browser tự cập nhật
```

Không cần chạy lại `npm run dev` sau mỗi lần sửa code.

## 🧪 Build Production

Để tạo bản build production:

```bash
npm run build
```

Các file build sẽ được tạo trong:

```text
dist/
```

Có thể kiểm tra bản build bằng:

```bash
npm run preview
```

## ⚠️ Troubleshooting

### `npm` không được nhận diện

Kiểm tra:

```bash
node -v
npm -v
```

Nếu không có version, hãy cài Node.js LTS rồi mở lại terminal.

### `npm install` bị lỗi

Thử:

```bash
npm cache verify
npm install
```

Nếu vẫn lỗi, kiểm tra phiên bản Node.js:

```bash
node -v
```

### Localhost không hiển thị

Kiểm tra terminal xem Vite có đang chạy không:

```bash
npm run dev
```

Sau đó mở URL được Vite cung cấp, ví dụ:

```text
http://localhost:5173/
```

### Map không hiển thị

Kiểm tra:

- Browser có Internet không.
- Leaflet đã được cài chưa.
- CSS của Leaflet đã được import.
- Browser Console có báo lỗi JavaScript không.

### API không trả dữ liệu

Kiểm tra Internet và thử mở API endpoint trong trình duyệt.

API trả về JSON là bình thường; endpoint API không phải một trang web có giao diện.

## 🤝 Development Workflow

Khi làm việc nhóm:

```bash
git pull
```

Sau khi chỉnh sửa:

```bash
git add .
git commit -m "Describe your changes"
git push
```

Khuyến nghị tạo branch riêng cho từng feature:

```bash
git checkout -b feature/your-feature
```

Ví dụ:

```bash
git checkout -b feature/areas
```

Sau đó push:

```bash
git push -u origin feature/areas
```

## 🚫 Files Not Committed

Không commit các thư mục/file được tạo tự động:

```text
node_modules/
dist/
```

Các dependency cần thiết được quản lý thông qua:

```text
package.json
package-lock.json
```

Người khác chỉ cần chạy:

```bash
npm install
```

để tạo lại `node_modules`.

## 🤖 Chatbot (Gemini)

Trợ lý trong khung chat gọi Gemini qua `POST /api/chat`. Model không tự nêu số liệu: nó gọi các công cụ trong `src/module/Chat/tools.js`, chạy ngay trên trình duyệt bằng đúng dữ liệu dashboard đang hiển thị (cách làm theo ReAct + PAL). API key chỉ nằm ở server.

```text
Chat.jsx ── agent.js ──POST /api/chat──▶ server/chatCore.js ──▶ Gemini
   ▲            │  (lời gọi công cụ)              │
   └─ tools.js ◀┘  chạy trên dữ liệu dashboard     └─ system prompt + danh sách công cụ cố định
```

### Chạy ở máy

1. Lấy key miễn phí tại https://aistudio.google.com/apikey
2. Sao chép `.env.example` thành `.env.local`, điền `GEMINI_API_KEY=...`
3. `npm run dev` (Vite tự phục vụ `/api/chat`, không cần cài thêm gì)

Nếu thiếu key, hết hạn mức hoặc mất mạng, chatbot tự trả lời theo luật và ghi rõ lý do.

### Deploy lên Vercel

Thêm biến môi trường `GEMINI_API_KEY` (và tùy chọn `GEMINI_MODEL`) trong Project Settings → Environment Variables. Thư mục `api/` được Vercel tự nhận thành serverless function.

### Lưu ý

- Free tier: Google có thể dùng nội dung gửi lên để cải thiện sản phẩm. Chatbot chỉ gửi câu hỏi và số liệu không khí công khai, không gửi thông tin đăng nhập.
- Hạn mức free tính theo project, xem số cụ thể trong AI Studio. Mỗi câu hỏi tốn 2–3 request (một lần chọn công cụ, một lần trả lời).
- Không đặt key vào biến `VITE_*`: các biến đó bị đóng gói vào code trình duyệt.
- Vị trí người dùng (`src/module/location.js`): chỉ xin quyền khi người dùng bấm "Dùng vị trí của tôi", hoặc tự lấy nếu trình duyệt đã cho phép từ trước. Tọa độ không rời khỏi trình duyệt; trợ lý chỉ nhận tên khu vực gần nhất và khoảng cách làm tròn. Trợ lý chỉ hỗ trợ Hà Nội: ở ngoài khung ranh giới Hà Nội thì câu hỏi về "chỗ tôi" bị từ chối và trình duyệt chỉ gửi cờ `outside`; ở trong Hà Nội nhưng cách mọi trạm quá 15 km thì vẫn trả lời, kèm ghi chú số liệu chỉ mang tính tham khảo. Định vị cần HTTPS hoặc localhost.

## 🌍 Bản đồ quả cầu (MapLibre GL)

Trang Map dùng MapLibre GL ở chế độ quả cầu (`src/module/map/GlobeMap.jsx`). Lần đầu mở Map trong phiên, một vệ tinh bay quanh Trái Đất, khóa mục tiêu rồi camera lao xuống khu vực đang chọn (`src/module/map/satelliteIntro.js`). Nút vệ tinh trên bản đồ làm lại hiệu ứng này và chỉ vào vị trí của bạn. Bấm hoặc nhấn Esc để bỏ qua; máy bật giảm chuyển động thì không chạy.

- Từ ngoài vũ trụ là ảnh vệ tinh NASA Blue Marble (NASA GIBS, miễn phí), zoom 5–7.5 chuyển dần sang OpenStreetMap để đọc tên đường. Sao, Ngân Hà và vệ tinh vẽ trong `src/module/map/space.js`.
- Vệ tinh là Sentinel-5P (Copernicus, chuyên đo ô nhiễm không khí), bay theo quỹ đạo gần cực nghiêng 98.7°. Tốc độ được tua nhanh và độ cao phóng đại để dễ nhìn.
- Cần WebGL. Trình duyệt không có WebGL thì tự dùng bản đồ Leaflet cũ (`src/module/StationMap.jsx`).
- Worker của MapLibre được trỏ tới bằng `setWorkerUrl` vì Vite đổi chỗ file khi đóng gói.
