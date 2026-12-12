import requests


def send_webhook_alert(webhook_url: str, dataset_name: str, insights: list[str], strict_passed: bool) -> bool:
    """Sends a formatted summary alert to a Slack or Discord incoming webhook."""
    if not webhook_url:
        return False

    status_label = "PASSED" if strict_passed else "FAILED (--strict gate triggered)"
    clean_lines = [line.replace("**", "") for line in insights[:6]]
    body_text = "\n".join(f"• {line}" for line in clean_lines)

    is_discord = "discord.com/api/webhooks" in webhook_url
    message = f"**Data Quality Profiler [{status_label}] — `{dataset_name}`**\n{body_text}"
    payload = {"content": message} if is_discord else {"text": message}

    try:
        resp = requests.post(webhook_url, json=payload, timeout=10)
        return resp.status_code in (200, 204)
    except requests.RequestException:
        return False
