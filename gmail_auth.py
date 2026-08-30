"""
Gmail OAuth + read/label-modify helpers for the Streamlit spam detector.

Everything the classifier needs (subject + body text, then push-to-spam)
is wrapped here so app.py just calls plain functions.
"""

import base64
import streamlit as st
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build

# gmail.modify = read + change labels (move to Spam / back to Inbox).
# Does NOT allow permanent delete or changing account settings.
SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def _client_config():
    """Pulls client_id / client_secret / redirect_uri from st.secrets.
    Never hardcode these in source — see secrets.toml setup in the README."""
    return {
        "web": {
            "client_id": st.secrets["gmail"]["client_id"],
            "client_secret": st.secrets["gmail"]["client_secret"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [st.secrets["gmail"]["redirect_uri"]],
        }
    }


def build_flow():
    # PKCE is opt-in security for public clients that can't hold a secret
    # (mobile/SPA apps). This is a confidential "Web application" client
    # with a client_secret, so PKCE isn't required — and it's actively
    # harmful here: the code_verifier can't survive Streamlit's session
    # reset on the full-page redirect back from Google's consent screen.
    return Flow.from_client_config(
        _client_config(),
        scopes=SCOPES,
        redirect_uri=st.secrets["gmail"]["redirect_uri"],
        autogenerate_code_verifier=False,
    )


def get_auth_url():
    flow = build_flow()
    auth_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    st.session_state["oauth_state"] = state
    return auth_url


def exchange_code_for_credentials(code: str) -> Credentials:
    flow = build_flow()
    flow.fetch_token(code=code)
    return flow.credentials




def credentials_to_dict(creds: Credentials) -> dict:
    return {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "scopes": creds.scopes,
    }


def credentials_from_dict(d: dict) -> Credentials:
    creds = Credentials(**d)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    return creds


def build_gmail_service(creds: Credentials):
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


# ── FETCHING MAIL ────────────────────────────────────────────────────────────

def _decode_part(data: str) -> str:
    if not data:
        return ""
    try:
        return base64.urlsafe_b64decode(data.encode("UTF-8")).decode("UTF-8", errors="ignore")
    except Exception:
        return ""


def _extract_body(payload: dict) -> str:
    """Walks Gmail's (possibly nested multipart) payload and pulls
    the best available text — prefers text/plain, falls back to text/html."""
    if not payload:
        return ""

    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        return _decode_part(payload["body"]["data"])

    html_fallback = ""
    for part in payload.get("parts", []) or []:
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return _decode_part(part["body"]["data"])
        if part.get("mimeType") == "text/html" and part.get("body", {}).get("data"):
            html_fallback = _decode_part(part["body"]["data"])
        if part.get("parts"):
            nested = _extract_body(part)
            if nested:
                return nested

    if not html_fallback and payload.get("body", {}).get("data"):
        html_fallback = _decode_part(payload["body"]["data"])

    return html_fallback


def _fetch_message_detail(service, msg_id: str) -> dict:
    msg = service.users().messages().get(
        userId="me", id=msg_id, format="full"
    ).execute()
    headers = msg.get("payload", {}).get("headers", [])
    subject = next((h["value"] for h in headers if h["name"].lower() == "subject"), "(no subject)")
    body = _extract_body(msg.get("payload", {}))
    return {
        "id": msg["id"],
        "subject": subject,
        "body": body,
        "snippet": msg.get("snippet", ""),
    }


def fetch_recent_messages(service, max_results: int = 20, label_ids=None) -> list:
    """Returns a list of dicts: {id, subject, body, snippet}. Only pulls
    from INBOX by default so we don't re-scan mail already in Spam.

    max_results=None means "no limit" — paginates through the whole
    inbox, but still capped at SAFETY_CAP messages so a huge inbox can't
    turn a demo click into an unbounded, quota-draining fetch."""
    SAFETY_CAP = 500
    label_ids = label_ids or ["INBOX"]

    stubs, page_token = [], None
    while True:
        target = SAFETY_CAP if max_results is None else max_results
        remaining = target - len(stubs)
        if remaining <= 0:
            break
        resp = service.users().messages().list(
            userId="me",
            labelIds=label_ids,
            pageToken=page_token,
            maxResults=min(remaining, 500),  # Gmail API's own per-page cap
        ).execute()
        stubs.extend(resp.get("messages", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    return [_fetch_message_detail(service, s["id"]) for s in stubs]


def fetch_messages_by_ids(service, message_ids: list) -> list:
    return [_fetch_message_detail(service, mid) for mid in message_ids]


# ── INCREMENTAL SCANNING (Gmail History API) ────────────────────────────────

def get_current_history_id(service) -> str:
    """Snapshot to use as the baseline for the next incremental check."""
    profile = service.users().getProfile(userId="me").execute()
    return profile.get("historyId")


def fetch_new_message_ids_since(service, start_history_id: str, label_id: str = "INBOX"):
    """Returns new INBOX message IDs added since start_history_id, in
    reverse-chronological order (newest first). Returns None if the history
    window has expired (Gmail retains only ~7 days) — caller should fall
    back to a full scan in that case."""
    if not start_history_id:
        return None

    new_ids, seen, page_token = [], set(), None
    while True:
        try:
            resp = service.users().history().list(
                userId="me",
                startHistoryId=start_history_id,
                historyTypes=["messageAdded"],
                labelId=label_id,
                pageToken=page_token,
            ).execute()
        except Exception:
            return None  # expired/invalid startHistoryId

        for h in resp.get("history", []):
            for added in h.get("messagesAdded", []):
                mid = added["message"]["id"]
                if mid not in seen:
                    seen.add(mid)
                    new_ids.append(mid)

        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    return new_ids


def move_messages_to_spam(service, message_ids: list) -> None:
    for mid in message_ids:
        service.users().messages().modify(
            userId="me",
            id=mid,
            body={"addLabelIds": ["SPAM"], "removeLabelIds": ["INBOX"]},
        ).execute()
