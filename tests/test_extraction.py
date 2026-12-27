from rag_agent.extraction import drop_ungrounded, inject_endpoints_from_text, merge_chunk_results


def test_endpoints_with_same_path_are_kept():
    text = "### statuses\n| `get` | GET | `/statuses` |\n| `add` | POST | `/statuses` |\n- `GET /x/:id` - a\n- `GET /x/:xId` - b"
    found = inject_endpoints_from_text(text, "t", "f", "s")
    merged = merge_chunk_results([{"endpoints": found}])["endpoints"]
    assert [(e["method"], e["path"]) for e in merged] == [("GET", "/statuses"), ("POST", "/statuses"), ("GET", "/x/:id")]


def test_page_routes_and_invented_components_are_dropped():
    items = {
        "endpoints": [{"method": "GET", "path": "/login"}, {"method": "GET", "path": "/users"}],
        "components": [{"name": "Header.tsx"}, {"name": "TicketForm"}],
    }
    out = drop_ungrounded(items, {"f": "/login → LoginPage\n`GET /users`\nHeader.tsx"})
    assert [e["path"] for e in out["endpoints"]] == ["/users"]
    assert [c["name"] for c in out["components"]] == ["Header"]
