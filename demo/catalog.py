"""Static competition metrics, catalog schemas, and tool lookup for LifeMate Workbench."""
from __future__ import annotations

from typing import Any

SCORE_PROGRESSION = [
    {"version": "Baseline v1", "date": "2026-11-09", "score": 25.80, "milestone": "Initial ReAct baseline"},
    {"version": "V2 SFT", "date": "2026-11-12", "score": 34.40, "milestone": "TF-IDF router + LoRA"},
    {"version": "V5 Expanded", "date": "2026-11-13", "score": 44.20, "milestone": "Grounded SFT + quarantine"},
    {"version": "V6 Adapted", "date": "2026-11-15", "score": 49.30, "milestone": "9216 ctx + Chunked CE (r=128)"},
    {"version": "V7 Final", "date": "2026-11-16", "score": 49.60, "milestone": "+140 ASR variants & fixes"},
]

PRIVATE_BENCHMARK_METRICS = {
    "initial_private": 26.40,
    "final_private": 36.05,
    "asr_debug_delta": 9.65,
}

# Exact observed Colab L4 training/eval metrics from Train_Qwen3_4B_ZAIC2026_V7_L4_Max run
V7_LOSS_CURVE = [
    {"step": 25, "train_loss": 0.065383, "val_loss": 0.044015},
    {"step": 50, "train_loss": 0.051829, "val_loss": 0.030794},
    {"step": 75, "train_loss": 0.031092, "val_loss": 0.028547},
    {"step": 100, "train_loss": 0.022012, "val_loss": 0.024255},
    {"step": 125, "train_loss": 0.019634, "val_loss": 0.023858},
    {"step": 150, "train_loss": 0.010520, "val_loss": 0.022196},
    {"step": 175, "train_loss": 0.008970, "val_loss": 0.022535},
    {"step": 200, "train_loss": 0.009492, "val_loss": 0.020370},
    {"step": 225, "train_loss": 0.010393, "val_loss": 0.020438},
    {"step": 250, "train_loss": 0.011659, "val_loss": 0.019530},
    {"step": 275, "train_loss": 0.004430, "val_loss": 0.020328},
    {"step": 300, "train_loss": 0.001608, "val_loss": 0.021659},
]

V6_BEST_VAL_LOSS = 0.020576
L4_TOTAL_VRAM_GIB = 22.03
L4_PEAK_CHUNKED_VRAM_GIB = 14.02

FULL_CATALOG_APPS: dict[str, dict[str, Any]] = {
    "ewallet": {
        "id": "ewallet",
        "name_vi": "Ví điện tử",
        "group": "finance",
        "description": "Chuyển tiền gửi tiền nghìn triệu đồng nạp rút và kiểm tra số dư ví điện tử",
        "tools": [
            {"name": "ewallet.get_balance", "kind": "read", "parameters": {"type": "object", "properties": {}}},
            {
                "name": "ewallet.transfer",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"recipient_id": {"type": "string"}, "amount": {"type": "integer"}},
                    "required": ["recipient_id", "amount"],
                },
            },
        ],
    },
    "bill_payment": {
        "id": "bill_payment",
        "name_vi": "Thanh toán hóa đơn",
        "group": "finance",
        "description": "Tra cứu hóa đơn điện nước internet và thanh toán",
        "tools": [
            {
                "name": "bill_payment.list_bills",
                "kind": "read",
                "returns": "bill_payment.bills[]",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "bill_payment.pay",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bill_id": {"type": "string", "x-ref": "bill_payment.bills"},
                        "source": {"type": "string", "enum": ["ewallet", "bank"]},
                        "amount": {"type": "integer"},
                    },
                    "required": ["bill_id", "source"],
                },
            },
        ],
    },
    "banking": {
        "id": "banking",
        "name_vi": "Ngân hàng",
        "group": "finance",
        "description": "Chuyển khoản ngân hàng chuyển tiền nghìn triệu đồng xem số dư tài khoản",
        "tools": [
            {"name": "banking.get_balance", "kind": "read", "parameters": {"type": "object", "properties": {}}},
            {
                "name": "banking.transfer",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "account_id": {"type": "string", "x-ref": "banking.accounts"},
                        "amount": {"type": "integer"},
                    },
                    "required": ["account_id", "amount"],
                },
            },
        ],
    },
    "stocks": {
        "id": "stocks",
        "name_vi": "Chứng khoán",
        "group": "finance",
        "description": "Tra cứu giá cổ phiếu, danh mục và đặt lệnh mua bán",
        "tools": [
            {"name": "stocks.get_quote", "kind": "read", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}}},
            {"name": "stocks.get_portfolio", "kind": "read", "parameters": {"type": "object", "properties": {}}},
            {
                "name": "stocks.place_order",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}, "side": {"type": "string"}, "shares": {"type": "integer"}},
                    "required": ["ticker", "side", "shares"],
                },
            },
        ],
    },
    "food_delivery": {
        "id": "food_delivery",
        "name_vi": "Giao đồ ăn",
        "group": "lifestyle",
        "description": "Đặt đồ ăn đặt món quán ăn nhà hàng thực đơn tô phần suất phở bún cơm trà sữa cà phê",
        "tools": [
            {
                "name": "food_delivery.list_restaurants",
                "kind": "read",
                "returns": "food_delivery.restaurants[]",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
            {
                "name": "food_delivery.get_menu",
                "kind": "read",
                "returns": "food_delivery.menu[]",
                "parameters": {
                    "type": "object",
                    "properties": {"restaurant_id": {"type": "string", "x-ref": "food_delivery.restaurants"}},
                    "required": ["restaurant_id"],
                },
            },
            {
                "name": "food_delivery.place_order",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "restaurant_id": {"type": "string", "x-ref": "food_delivery.restaurants"},
                        "items": {"type": "array"},
                    },
                    "required": ["restaurant_id", "items"],
                },
            },
        ],
    },
    "ecommerce": {
        "id": "ecommerce",
        "name_vi": "Mua sắm trực tuyến",
        "group": "shopping",
        "description": "Kiểm tra trạng thái đơn hàng, giỏ hàng và yêu cầu trả hàng",
        "tools": [
            {
                "name": "ecommerce.order_status",
                "kind": "read",
                "returns": "ecommerce.orders[]",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "ecommerce.request_return",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string", "x-ref": "ecommerce.orders"}, "reason": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        ],
    },
    "grocery": {
        "id": "grocery",
        "name_vi": "Đi chợ siêu thị",
        "group": "shopping",
        "description": "Đi chợ siêu thị tìm mua sản phẩm yến mạch thực phẩm hộp gói và thêm vào giỏ hàng",
        "tools": [
            {
                "name": "grocery.search",
                "kind": "read",
                "returns": "grocery.products[]",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
            {
                "name": "grocery.add_to_cart",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"product_id": {"type": "string", "x-ref": "grocery.products"}, "quantity": {"type": "integer"}},
                    "required": ["product_id", "quantity"],
                },
            },
        ],
    },
    "weather": {
        "id": "weather",
        "name_vi": "Thời tiết",
        "group": "utilities",
        "description": "Xem dự báo thời tiết mưa nắng nhiệt độ độ ẩm gió",
        "tools": [
            {"name": "weather.get_forecast", "kind": "read", "parameters": {"type": "object", "properties": {"days": {"type": "integer"}}}},
        ],
    },
    "reminders": {
        "id": "reminders",
        "name_vi": "Nhắc nhở",
        "group": "productivity",
        "description": "Tạo nhắc nhở lịch hẹn báo thức mang áo mưa công việc theo giờ",
        "tools": [
            {
                "name": "reminders.create",
                "kind": "write",
                "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "time": {"type": "string"}}, "required": ["title"]},
            },
        ],
    },
    "ride_hailing": {
        "id": "ride_hailing",
        "name_vi": "Đặt xe công nghệ",
        "group": "transport",
        "description": "Ước tính cước và đặt xe máy hoặc ô tô",
        "tools": [
            {"name": "ride_hailing.get_quotes", "kind": "read", "parameters": {"type": "object", "properties": {}}},
            {"name": "ride_hailing.book", "kind": "write", "parameters": {"type": "object", "properties": {"vehicle": {"type": "string"}}}},
        ],
    },
    "parking": {
        "id": "parking",
        "name_vi": "Bãi đỗ xe",
        "group": "transport",
        "description": "Tìm bãi xe còn chỗ trống và đặt giữ chỗ đỗ",
        "tools": [
            {
                "name": "parking.find",
                "kind": "read",
                "returns": "parking.lots[]",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "parking.reserve",
                "kind": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"lot_id": {"type": "string", "x-ref": "parking.lots"}},
                    "required": ["lot_id"],
                },
            },
        ],
    },
    "sms": {
        "id": "sms",
        "name_vi": "Tin nhắn SMS",
        "group": "communication",
        "description": "Gửi tin nhắn xác nhận qua SMS",
        "tools": [
            {
                "name": "sms.send",
                "kind": "write",
                "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "message": {"type": "string"}}},
            },
        ],
    },
}


def get_catalog_tools_map() -> dict[str, dict[str, Any]]:
    tools_map: dict[str, dict[str, Any]] = {}
    for app in FULL_CATALOG_APPS.values():
        for t in app.get("tools", []):
            tools_map[t["name"]] = t
    return tools_map
