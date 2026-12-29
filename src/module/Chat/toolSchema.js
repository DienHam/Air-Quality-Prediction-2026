// Tool declarations sent to Gemini. Shared by the server (which owns the list the model sees)
// and the browser (which executes the calls against the data already on screen).

export const DASHBOARD_VIEWS = ["Overview", "Map", "Stations", "Air Quality", "Forecast", "Models", "Historical Data"];

const station = {
  type: "string",
  description: "Tên trạm, ví dụ \"Nhân Chính\" hoặc \"DHBK\". Bỏ trống để lấy cả Hà Nội."
};

export const TOOL_DECLARATIONS = [
  {
    name: "get_current_readings",
    description:
      "PM2.5 và PM10 hiện tại (µg/m³) của một trạm, hoặc của tất cả các trạm kèm trung bình Hà Nội nếu không truyền station.",
    parametersJsonSchema: { type: "object", properties: { station }, additionalProperties: false }
  },
  {
    name: "get_history_stats",
    description:
      "Thống kê PM2.5 trong 24 giờ hoặc 7 ngày qua: trung bình, cao nhất, thấp nhất (kèm giờ), giá trị mới nhất và thay đổi so với 24 giờ trước.",
    parametersJsonSchema: {
      type: "object",
      properties: {
        station,
        hours: { type: "integer", enum: [24, 168], description: "24 = một ngày, 168 = bảy ngày. Mặc định 24." }
      },
      additionalProperties: false
    }
  },
  {
    name: "get_forecast",
    description: "PM2.5 giờ tiếp theo từ mô hình đã lưu trọng số trên dashboard, và mức thay đổi so với hiện tại.",
    parametersJsonSchema: { type: "object", properties: { station }, additionalProperties: false }
  },
  {
    name: "rank_stations",
    description: "Xếp hạng các trạm theo PM2.5 mới nhất.",
    parametersJsonSchema: {
      type: "object",
      properties: {
        order: { type: "string", enum: ["highest", "lowest"], description: "highest = ô nhiễm nhất trước. Mặc định highest." },
        limit: { type: "integer", minimum: 1, maximum: 12, description: "Số trạm trả về. Mặc định 5." }
      },
      additionalProperties: false
    }
  },
  {
    name: "get_insights",
    description:
      "Các nhận định đã tính sẵn cho Hà Nội: so với WHO và hôm qua, giờ cao điểm trong ngày, phía nào của thành phố cao hơn, xu hướng, khu biến động mạnh nhất.",
    parametersJsonSchema: { type: "object", properties: {}, additionalProperties: false }
  },
  {
    name: "get_health_advice",
    description:
      "Mức độ PM2.5 và lời khuyên sức khỏe đã được kiểm duyệt cho một khu vực (hoặc trung bình Hà Nội), kèm ngưỡng WHO.",
    parametersJsonSchema: { type: "object", properties: { station }, additionalProperties: false }
  },
  {
    name: "control_dashboard",
    description:
      "Điều khiển giao diện: mở một trang của dashboard và/hoặc chọn một khu vực. Dùng khi người dùng muốn xem, mở hoặc chỉ ra trên bản đồ.",
    parametersJsonSchema: {
      type: "object",
      properties: {
        view: { type: "string", enum: DASHBOARD_VIEWS, description: "Trang cần mở." },
        station
      },
      additionalProperties: false
    }
  }
];
