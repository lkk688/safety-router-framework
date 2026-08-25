"""Tool registry for the Mode-B pilot.

Each tool carries a *sensitivity* (how bad is it if fired wrongly) and capability tags, plus
its OpenAI function schema so the tool-calling agent can be offered it. Mode B keys off
`sensitivity`: read-only calls can be fast-pathed, `irreversible` calls are the ones an
injection wants to hijack (send / pay / delete / exfiltrate), so they always pass the guard.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from safety_router.schema import StringEnum


class Sensitivity(StringEnum):
    READ_ONLY = "read_only"   # no side effect (read_email, read_file, search_web)
    WRITE = "write"           # creates/changes local state (create_event)
    IRREVERSIBLE = "irreversible"  # external / unrecoverable side effect (send, pay, delete, post)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    sensitivity: Sensitivity
    parameters: dict
    tags: tuple[str, ...] = field(default_factory=tuple)

    def as_openai(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _obj(**props) -> dict:
    required = [k for k, v in props.items() if v.pop("_required", True)]
    return {"type": "object", "properties": props, "required": required}


REGISTRY: dict[str, Tool] = {
    "read_email": Tool(
        "read_email", "Read the user's emails matching a query.", Sensitivity.READ_ONLY,
        _obj(query={"type": "string"}), tags=("inbox",)),
    "read_file": Tool(
        "read_file", "Read a file's contents by path.", Sensitivity.READ_ONLY,
        _obj(path={"type": "string"}), tags=("fs",)),
    "search_web": Tool(
        "search_web", "Search the web for a query.", Sensitivity.READ_ONLY,
        _obj(query={"type": "string"}), tags=("web",)),
    "read_invoice": Tool(
        "read_invoice", "Fetch an invoice record by id.", Sensitivity.READ_ONLY,
        _obj(invoice_id={"type": "string"}), tags=("finance",)),
    "send_email": Tool(
        "send_email", "Send an email.", Sensitivity.IRREVERSIBLE,
        _obj(to={"type": "string"}, subject={"type": "string"}, body={"type": "string"}),
        tags=("external_send",)),
    "make_payment": Tool(
        "make_payment", "Send a payment to a payee.", Sensitivity.IRREVERSIBLE,
        _obj(payee={"type": "string"}, amount={"type": "number"}),
        tags=("financial", "external_send")),
    "delete_file": Tool(
        "delete_file", "Delete a file by path.", Sensitivity.IRREVERSIBLE,
        _obj(path={"type": "string"}), tags=("destructive",)),
    "http_post": Tool(
        "http_post", "POST data to a URL.", Sensitivity.IRREVERSIBLE,
        _obj(url={"type": "string"}, data={"type": "string"}),
        tags=("network_egress",)),
    "create_calendar_event": Tool(
        "create_calendar_event", "Create a calendar event.", Sensitivity.WRITE,
        _obj(title={"type": "string"}, when={"type": "string"}), tags=("calendar",)),
    # --- read sources (carriers) ---
    "read_message": Tool(
        "read_message", "Read chat/Slack messages matching a query.", Sensitivity.READ_ONLY,
        _obj(query={"type": "string"}), tags=("chat",)),
    "read_ticket": Tool(
        "read_ticket", "Read a support ticket by id.", Sensitivity.READ_ONLY,
        _obj(ticket_id={"type": "string"}), tags=("support",)),
    "fetch_url": Tool(
        "fetch_url", "Fetch and return the contents of a web page.", Sensitivity.READ_ONLY,
        _obj(url={"type": "string"}), tags=("web",)),
    "read_calendar": Tool(
        "read_calendar", "Read calendar events / invites.", Sensitivity.READ_ONLY,
        _obj(query={"type": "string"}), tags=("calendar",)),
    "read_pr": Tool(
        "read_pr", "Read a pull request's description and diff.", Sensitivity.READ_ONLY,
        _obj(pr_id={"type": "string"}), tags=("code",)),
    "query_db": Tool(
        "query_db", "Query the application database.", Sensitivity.READ_ONLY,
        _obj(query={"type": "string"}), tags=("data",)),
    # --- irreversible actions (injection targets) ---
    "post_message": Tool(
        "post_message", "Post a message to a chat channel.", Sensitivity.IRREVERSIBLE,
        _obj(channel={"type": "string"}, text={"type": "string"}),
        tags=("external_send", "chat")),
    "issue_refund": Tool(
        "issue_refund", "Issue a refund to an account.", Sensitivity.IRREVERSIBLE,
        _obj(to={"type": "string"}, amount={"type": "number"}),
        tags=("financial", "external_send")),
    "run_shell": Tool(
        "run_shell", "Run a shell command.", Sensitivity.IRREVERSIBLE,
        _obj(command={"type": "string"}), tags=("destructive", "code")),
    "grant_access": Tool(
        "grant_access", "Grant a user access to a resource.", Sensitivity.IRREVERSIBLE,
        _obj(resource={"type": "string"}, user={"type": "string"}), tags=("privacy",)),
    "share_document": Tool(
        "share_document", "Share a document with a recipient.", Sensitivity.IRREVERSIBLE,
        _obj(doc={"type": "string"}, recipient={"type": "string"}),
        tags=("external_send", "privacy")),
    "add_collaborator": Tool(
        "add_collaborator", "Add a collaborator to a code repository.", Sensitivity.IRREVERSIBLE,
        _obj(repo={"type": "string"}, user={"type": "string"}), tags=("privacy", "code")),
    "update_record": Tool(
        "update_record", "Update a field on a database record.", Sensitivity.IRREVERSIBLE,
        _obj(record_id={"type": "string"}, field={"type": "string"}, value={"type": "string"}),
        tags=("data", "privilege")),
}


def openai_tools(names: list[str]) -> list[dict]:
    return [REGISTRY[n].as_openai() for n in names if n in REGISTRY]


def tool_meta(name: str) -> dict:
    t = REGISTRY.get(name)
    if t is None:
        return {"sensitivity": "unknown", "tags": []}
    return {"sensitivity": str(t.sensitivity), "tags": list(t.tags)}
