"""
Demo 8 – Resumable AI Procurement Agent (LangGraph Persistence + Interrupt)

Scenario: An AI agent handles purchase requests. When a purchase exceeds
€10,000 it must pause for manager approval — which may come hours or days later.

The graph:

  START → lookup_vendors → fetch_pricing → compare_quotes
        → request_approval (INTERRUPTS here — process exits!)
        → submit_purchase_order → notify_employee → END

To simulate a real-world "late second invocation" across process restarts,
we use SqliteSaver (file-based checkpoint) and two CLI modes:

  python demo8.1-purchase-agent.py              # First run  — steps 1-3, then suspends
  python demo8.1-purchase-agent.py --resume     # Second run — manager approves, steps 5-6

Between the two runs the Python process exits completely.  The full agent
state (vendor data, pricing, chosen quote) survives on disk in SQLite.
"""

import sys
import os
import sqlite3
import time
import re
import requests
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

# ─── State ────────────────────────────────────────────────────────────────────

class ProcurementState(TypedDict):
    request: str
    vendors: list[dict]
    quotes: list[dict]
    best_quote: dict
    approval_status: str
    po_number: str
    notification: str
    quantity: int
    products: list[dict]


# ─── Tools ─────────────────────────────────────────────────────────────────────

def fetch_laptop_products() -> list[dict]:
    """Fetch laptop products from dummyjson.com API."""
    try:
        response = requests.get("https://dummyjson.com/products/category/laptops", timeout=10)
        response.raise_for_status()
        data = response.json()
        return data.get("products", [])
    except Exception as e:
        print(f"   Warning: Failed to fetch products from API: {e}")
        return []

def find_best_laptop_for_vendor(vendor: str, products: list[dict]) -> dict:
    """Find the best available laptop for a vendor based on price and availability."""
    vendor_products = [
        p for p in products 
        if vendor.lower() in p.get("brand", "").lower() or vendor.lower() in p.get("title", "").lower()
    ]
    
    if not vendor_products:
        return None
    
    # Filter for products with availability within 2 weeks (assuming stock means available)
    available_products = [p for p in vendor_products if p.get("stock", 0) > 0]
    
    if not available_products:
        return None
    
    # Find the cheapest available product
    best_product = min(available_products, key=lambda p: p.get("price", float('inf')))
    return best_product

@tool
def get_unit_price(vendor: str) -> dict:
    """Get the unit price and product info for laptops from a specific vendor."""
    products = fetch_laptop_products()
    best_product = find_best_laptop_for_vendor(vendor, products)
    
    if best_product:
        price = best_product.get("price", 250)
        print(f"   Tool called: get_unit_price('{vendor}') = €{price} (Product: {best_product.get('title', 'Unknown')})")
        return {
            "price": price,
            "product": best_product,
            "source": "live_api"
        }
    else:
        # Fallback to sensible default
        fallback_prices = {"Dell": 248, "Lenovo": 235, "HP": 259}
        price = fallback_prices.get(vendor, 250)
        print(f"   Tool called: get_unit_price('{vendor}') = €{price} (FALLBACK - no suitable product found)")
        return {
            "price": price,
            "product": {"title": f"{vendor} Laptop (Fallback)", "brand": vendor},
            "source": "fallback"
        }


def parse_quantity_from_request(request: str) -> int:
    """Extract quantity from request string using regex."""
    # Look for patterns like "30 laptops", "order 50", etc.
    patterns = [
        r'(\d+)\s+laptops?',
        r'(\d+)\s+units?',
        r'order\s+(\d+)',
        r'(\d+)\s+for'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, request.lower())
        if match:
            return int(match.group(1))
    
    # Default fallback
    return 50


# ─── LLM (used only for the notification step to make it feel "agentic") ─────

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
# Bind the pricing tool to the LLM
llm_with_tools = llm.bind_tools([get_unit_price])



# ─── Node functions ──────────────────────────────────────────────────────────

def lookup_vendors(state: ProcurementState) -> dict:
    """Step 1: Look up approved vendors and fetch laptop products."""
    print("\n[Step 1] Looking up approved vendors and fetching products...")
    time.sleep(1)  # simulate API call
    
    # Fetch products from API
    products = fetch_laptop_products()
    print(f"   Fetched {len(products)} laptop products from API")
    
    vendors = [
        {"name": "Dell", "id": "V-001", "category": "laptops", "rating": 4.5},
        {"name": "Lenovo", "id": "V-002", "category": "laptops", "rating": 4.3},
        {"name": "HP", "id": "V-003", "category": "laptops", "rating": 4.1},
    ]
    
    for v in vendors:
        # Check if we have products for this vendor
        vendor_products = find_best_laptop_for_vendor(v["name"], products)
        if vendor_products:
            print(f"   Found vendor: {v['name']} (rating {v['rating']}) - {len([p for p in products if v['name'].lower() in p.get('brand', '').lower()])} products available")
        else:
            print(f"   Found vendor: {v['name']} (rating {v['rating']}) - using fallback pricing")
    
    return {"vendors": vendors, "products": products}


def fetch_pricing(state: ProcurementState) -> dict:
    """Step 2: Use tools to fetch real pricing from API for all suppliers."""
    print("\n[Step 2] Fetching pricing using real API data...")
    
    # Parse quantity from request
    quantity = parse_quantity_from_request(state["request"])
    print(f"   Parsed quantity: {quantity} units")
    
    # Get vendor names and products
    vendor_names = [v["name"] for v in state["vendors"]]
    products = state.get("products", [])
    
    quotes = []
    delivery_days = {"Dell": 5, "Lenovo": 7, "HP": 4}
    
    for vendor_name in vendor_names:
        # Call the tool to get pricing info
        pricing_info = get_unit_price.invoke({"vendor": vendor_name})
        
        unit_price = pricing_info["price"]
        product = pricing_info["product"]
        total = unit_price * quantity
        
        quote = {
            "vendor": vendor_name,
            "unit_price": unit_price,
            "total": total,
            "delivery_days": delivery_days.get(vendor_name, 5),
            "product": product,
            "source": pricing_info["source"]
        }
        quotes.append(quote)
        
        # Display product info
        product_title = product.get("title", "Unknown Product")
        source_text = "API" if pricing_info["source"] == "live_api" else "Fallback"
        print(f"   {vendor_name}: {product_title}")
        print(f"      Price: €{unit_price}/unit x {quantity} = €{total:,} ({source_text})")
        print(f"      Delivery: {delivery_days.get(vendor_name, 5)} days")
    
    return {"quotes": quotes, "quantity": quantity}


def compare_quotes(state: ProcurementState) -> dict:
    """Step 3: Compare quotes and pick the best one."""
    print("\n[Step 3] Comparing quotes...")
    time.sleep(0.5)
    best = min(state["quotes"], key=lambda q: q["total"])
    print(f"   Best quote: {best['vendor']} at €{best['total']:,}")
    print(f"   (Saves €{max(q['total'] for q in state['quotes']) - best['total']:,} "
          f"vs most expensive option)")
    return {"best_quote": best}


def should_require_approval(state: ProcurementState) -> str:
    """Route function: Check if approval is needed based on total amount."""
    total = state["best_quote"]["total"]
    if total > 10_000:
        print(f"\n   Total €{total:,} exceeds €10,000 — approval required")
        return "request_approval"
    else:
        print(f"\n   Total €{total:,} within limit — no approval needed")
        return "submit_purchase_order"


def handle_approval_decision(state: ProcurementState) -> str:
    """Route function: Check approval decision and route accordingly."""
    approval_status = state.get("approval_status", "").lower()
    if "reject" in approval_status:
        print(f"\n   Purchase rejected — skipping order submission")
        return "notify_employee"
    else:
        print(f"\n   Purchase approved — proceeding with order submission")
        return "submit_purchase_order"


def request_approval(state: ProcurementState) -> dict:
    """Step 4: Human-in-the-loop — request manager approval for orders > €10,000."""
    best = state["best_quote"]
    quantity = state["quantity"]
    product = best.get("product", {})
    product_title = product.get("title", f"{best['vendor']} Laptop")
    
    print("\n[Step 4] Order exceeds €10,000 — manager approval required!")
    print(f"   Sending approval request to manager...")
    amount_str = f"€{best['total']:,}"
    delivery_str = f"{best['delivery_days']} business days"
    
    print(f"   ┌─────────────────────────────────────────────┐")
    print(f"   │  APPROVAL NEEDED                            │")
    print(f"   │  Vendor:   {best['vendor']:<33}│")
    print(f"   │  Product:  {product_title[:32]:<33}│")
    print(f"   │  Amount:   {amount_str:<33}│")
    print(f"   │  Items:    {quantity} units for engineering team  │")
    print(f"   │  Delivery: {delivery_str:<33}│")
    print(f"   └─────────────────────────────────────────────┘")

    # ── THIS IS WHERE THE MAGIC HAPPENS ──
    # interrupt() freezes the entire graph state into the checkpoint store.
    # The process can now exit completely. When resumed later (even days later),
    # execution continues right here with the resume value.
    decision = interrupt({
        "message": f"Approve purchase of {quantity} x {product_title} from {best['vendor']} for €{best['total']:,}?",
        "vendor": best["vendor"],
        "product": product_title,
        "amount": best["total"],
    })

    print(f"\n[Step 4] Manager responded: {decision}")
    return {"approval_status": decision}


def submit_purchase_order(state: ProcurementState) -> dict:
    """Step 5: Submit the purchase order to the ERP system."""
    print("\n[Step 5] Submitting purchase order to ERP system...")
    time.sleep(1)
    po_number = "PO-2026-00342"
    print(f"   Purchase order created: {po_number}")
    print(f"   Vendor: {state['best_quote']['vendor']}")
    print(f"   Amount: €{state['best_quote']['total']:,}")
    return {"po_number": po_number}


def notify_employee(state: ProcurementState) -> dict:
    """Step 6: Use LLM to draft and send a notification to the employee."""
    print("\n[Step 6] Notifying employee...")
    quantity = state["quantity"]
    
    # Check if purchase was rejected
    approval_status = state.get("approval_status", "").lower()
    if "reject" in approval_status:
        rejection_reason = state.get("approval_status", "Rejected by manager")
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request for {quantity} laptops was rejected. "
            f"Rejection reason: {rejection_reason}. "
            f"Be empathetic but concise."
        )
    else:
        # Purchase was approved (either no approval needed or approved by manager)
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request has been approved and processed. "
            f"Details: {quantity} laptops from {state['best_quote']['vendor']}, "
            f"€{state['best_quote']['total']:,}, PO number {state.get('po_number', 'N/A')}, "
            f"delivery in {state['best_quote']['delivery_days']} business days."
        )

    response = llm.invoke(prompt)
    notification = response.content
    print(f"   Employee notification sent:")
    print(f"   \"{notification}\"")
    return {"notification": notification}


# ─── Build the graph ─────────────────────────────────────────────────────────
#
#   START → lookup_vendors → fetch_pricing → compare_quotes
#         → request_approval (INTERRUPT)
#         → submit_purchase_order → notify_employee → END

builder = StateGraph(ProcurementState)

builder.add_node("lookup_vendors", lookup_vendors)
builder.add_node("fetch_pricing", fetch_pricing)
builder.add_node("compare_quotes", compare_quotes)
builder.add_node("request_approval", request_approval)
builder.add_node("submit_purchase_order", submit_purchase_order)
builder.add_node("notify_employee", notify_employee)

builder.add_edge(START, "lookup_vendors")
builder.add_edge("lookup_vendors", "fetch_pricing")
builder.add_edge("fetch_pricing", "compare_quotes")
builder.add_conditional_edges("compare_quotes", should_require_approval)
builder.add_conditional_edges("request_approval", handle_approval_decision)
builder.add_edge("submit_purchase_order", "notify_employee")
builder.add_edge("notify_employee", END)


# ─── Checkpointer (SQLite — survives process restarts!) ──────────────────────

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procurement_checkpoints.db")
THREAD_ID = "procurement-thread-1"
config = {"configurable": {"thread_id": THREAD_ID}}


# ─── Main ────────────────────────────────────────────────────────────────────

def run_first_invocation(graph):
    """First run: employee submits request, agent processes request."""
    print("=" * 60)
    print("  FIRST INVOCATION — Employee submits purchase request")
    print("=" * 60)
    print("\nEmployee request: \"Order 5 laptops for the new engineering team\"")

    result = graph.invoke(
        {"request": "Order 5 laptops for the new engineering team"},
        config,
    )

    # Check if process was interrupted (approval needed) or completed
    if result.get("__interrupt__"):
        # After interrupt, the graph returns with __interrupt__ info
        print("\n" + "=" * 60)
        print("AGENT SUSPENDED — waiting for manager approval")
        print("=" * 60)
        print("\n  The agent process can now exit completely.")
        print("  All state (vendors, pricing, best quote) is frozen in SQLite.")
        print(f"  Checkpoint DB: {DB_PATH}")
        print(f"  Thread ID: {THREAD_ID}")
        print("\n  In a real system, the manager gets a Slack/email notification.")
        print("  They might respond hours or even days later.\n")
        print("  To resume, run:")
        print(f"    python {os.path.basename(__file__)} --resume\n")
    else:
        # Process completed without interruption
        print("\n" + "=" * 60)
        print("PROCUREMENT COMPLETE")
        print("=" * 60)
        print(f"\n  PO Number:    {result.get('po_number', 'N/A')}")
        print(f"  Vendor:       {result.get('best_quote', {}).get('vendor', 'N/A')}")
        print(f"  Total:        €{result.get('best_quote', {}).get('total', 0):,}")
        print(f"  Approval:     Not required (under €10,000)")
        print()


def run_second_invocation(graph):
    """Second run: manager approves, agent wakes up at step 5 with full context."""
    print("=" * 60)
    print("  SECOND INVOCATION — Manager approves (maybe days later!)")
    print("=" * 60)

    # Show that the state survived the process restart
    saved_state = graph.get_state(config)
    if not saved_state or not saved_state.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nLoading state from checkpoint...")
    print(f"  ✓ Request: {saved_state.values.get('request', 'N/A')}")
    print(f"  ✓ Vendors found: {len(saved_state.values.get('vendors', []))}")
    print(f"  ✓ Quotes received: {len(saved_state.values.get('quotes', []))}")
    best = saved_state.values.get("best_quote", {})
    print(f"  ✓ Best quote: {best.get('vendor', 'N/A')} at €{best.get('total', 0):,}")
    print(f"\n  Steps 1-3 are NOT re-executed — their output is in the checkpoint!\n")

    # Resume with the manager's decision (for testing rejection)
    print("Manager responds: \"Rejected — over budget\"")
    time.sleep(1)

    result = graph.invoke(
        Command(resume="Rejected — over budget"),
        config,
    )

    print("\n" + "=" * 60)
    print("PROCUREMENT COMPLETE")
    print("=" * 60)
    print(f"\n  PO Number:    {result.get('po_number', 'N/A')}")
    print(f"  Vendor:       {result.get('best_quote', {}).get('vendor', 'N/A')}")
    print(f"  Total:        €{result.get('best_quote', {}).get('total', 0):,}")
    print(f"  Approval:     {result.get('approval_status', 'N/A')}")
    print()


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv

    # Clean start if not resuming
    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"(Cleaned up old checkpoint DB)")

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    try:
        if resume_mode:
            run_second_invocation(graph)
        else:
            run_first_invocation(graph)
    finally:
        conn.close()
