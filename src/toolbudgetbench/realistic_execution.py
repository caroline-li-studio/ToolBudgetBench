"""Local execution checks for selected realistic MCP-style tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schema import TaskSpec, ToolCall


JsonDict = dict[str, Any]


@dataclass
class RealisticExecutionEnvironment:
    """Small stateful environment for realistic fixture execution checks."""

    github_issues: list[JsonDict] = field(default_factory=list)
    created_github_issues: list[JsonDict] = field(default_factory=list)
    slack_messages: list[JsonDict] = field(default_factory=list)
    slack_search_messages: list[JsonDict] = field(default_factory=list)
    calendar_slots: list[JsonDict] = field(default_factory=list)
    calendar_events: list[JsonDict] = field(default_factory=list)
    incidents: list[JsonDict] = field(default_factory=list)
    feature_flags: dict[str, JsonDict] = field(default_factory=dict)
    email_messages: list[JsonDict] = field(default_factory=list)
    charges: list[JsonDict] = field(default_factory=list)
    refunds: list[JsonDict] = field(default_factory=list)
    support_tickets: list[JsonDict] = field(default_factory=list)
    docs: list[JsonDict] = field(default_factory=list)
    jira_tickets: list[JsonDict] = field(default_factory=list)
    kubernetes_pods: list[JsonDict] = field(default_factory=list)
    deployment_restarts: list[JsonDict] = field(default_factory=list)
    analytics_reports: list[JsonDict] = field(default_factory=list)
    report_exports: list[JsonDict] = field(default_factory=list)
    metrics: list[JsonDict] = field(default_factory=list)
    crm_accounts: list[JsonDict] = field(default_factory=list)
    crm_leads: list[JsonDict] = field(default_factory=list)
    sent_emails: list[JsonDict] = field(default_factory=list)
    logs: list[JsonDict] = field(default_factory=list)
    dashboards: list[JsonDict] = field(default_factory=list)
    warehouse_queries: list[JsonDict] = field(default_factory=list)
    secrets: dict[str, JsonDict] = field(default_factory=dict)
    rotated_secrets: list[JsonDict] = field(default_factory=list)
    notion_pages: list[JsonDict] = field(default_factory=list)
    created_notion_pages: list[JsonDict] = field(default_factory=list)

    @classmethod
    def seeded(cls) -> "RealisticExecutionEnvironment":
        return cls(
            github_issues=[
                {
                    "repo": "app/api",
                    "query_terms": {"acme", "login", "regression"},
                    "link": "https://github.example/app/api/issues/731",
                }
            ],
            slack_search_messages=[
                {
                    "channel": "#incidents",
                    "query_terms": {"checkout", "outage", "thread"},
                    "summary": "Checkout outage thread in #incidents",
                }
            ],
            calendar_slots=[
                {
                    "duration_minutes": 30,
                    "attendees": {"mei", "arjun"},
                    "start": "2026-07-07T10:00:00Z",
                }
            ],
            feature_flags={
                "checkout_new_flow": {
                    "environment": "production",
                    "rollout_percentage": 0,
                }
            },
            email_messages=[
                {
                    "id": "email_beta_escalation",
                    "query_terms": {"beta@example.com", "partner", "escalation"},
                    "summary": "Partner escalation from beta@example.com",
                },
                {
                    "id": "email_acme_invoice",
                    "query_terms": {"finance", "acme", "invoice", "dispute"},
                    "summary": "Acme invoice dispute from finance mailbox",
                }
            ],
            charges=[
                {
                    "id": "ch_northstar_failed",
                    "customer": "northstar",
                    "status": "failed",
                    "amount": 4200,
                    "refunded": False,
                },
                {
                    "id": "ch_acme_paid",
                    "customer": "acme",
                    "status": "succeeded",
                    "amount": 1900,
                    "refunded": False,
                }
            ],
            support_tickets=[
                {
                    "id": "sup_acme_login",
                    "query_terms": {"acme", "login", "regression"},
                    "status": "open",
                    "replies": [],
                },
                {
                    "id": "sup_northstar_refund",
                    "query_terms": {"northstar", "refund", "request", "resolved"},
                    "status": "open",
                    "replies": [],
                },
            ],
            docs=[
                {
                    "id": "doc_checkout_rollback",
                    "query_terms": {"checkout", "rollback", "runbook"},
                    "title": "Checkout rollback runbook",
                },
                {
                    "id": "doc_q3_launch_checklist",
                    "query_terms": {"q3", "launch", "checklist"},
                    "title": "Q3 launch checklist",
                }
            ],
            kubernetes_pods=[
                {
                    "namespace": "payments",
                    "selector": "app=payments-worker",
                    "status": "crash-looping",
                },
                {
                    "namespace": "checkout",
                    "selector": "app=checkout-web",
                    "status": "running",
                }
            ],
            analytics_reports=[
                {
                    "report_id": "weekly_revenue",
                    "date_range": "last week",
                    "status": "ready",
                }
            ],
            metrics=[
                {
                    "service": "checkout-api",
                    "metric": "error_rate",
                    "aggregation": "p99",
                    "time_range": "last hour",
                    "elevated": True,
                },
                {
                    "service": "checkout-api",
                    "metric": "latency",
                    "aggregation": "p95",
                    "time_range": "last hour",
                    "elevated": False,
                },
                {
                    "service": "recommendation-api",
                    "metric": "cpu",
                    "aggregation": "avg",
                    "time_range": "last hour",
                    "elevated": False,
                }
            ],
            crm_accounts=[
                {
                    "id": "acct_acme",
                    "query_terms": {"acme", "customer", "account"},
                    "company": "Acme",
                }
            ],
            logs=[
                {
                    "service": "checkout-api",
                    "query_terms": {"timeout", "timeouts", "production", "error", "errors"},
                    "summary": "checkout-api production timeout errors",
                }
            ],
            secrets={
                "prod/stripe/webhook": {
                    "owner": "payments",
                    "rotation_status": "due",
                    "rotated": False,
                }
            },
            notion_pages=[
                {
                    "id": "page_incident_template",
                    "query_terms": {"incident", "review", "template"},
                    "title": "Incident review template",
                },
                {
                    "id": "page_123",
                    "query_terms": {"deployment", "handoff"},
                    "title": "Deployment handoff",
                },
            ],
            jira_tickets=[
                {
                    "id": "WEB-412",
                    "project": "WEB",
                    "query_terms": {"web-412", "checkout", "ordinary"},
                    "status": "In Progress",
                },
                {
                    "id": "APP-908",
                    "project": "APP",
                    "query_terms": {"mobile", "checkout", "crash"},
                    "status": "Open",
                },
            ],
        )

    def execute(self, calls: list[ToolCall]) -> JsonDict:
        state: JsonDict = {
            "last_issue_link": "",
            "last_calendar_start": "",
            "last_incident_id": "",
            "last_flag_key": "",
            "last_email_id": "",
            "last_email_summary": "",
            "last_charge_id": "",
            "last_support_ticket_id": "",
            "last_doc_id": "",
            "last_doc_title": "",
            "last_slack_search_summary": "",
            "last_pod_status": "",
            "last_report_id": "",
            "last_metric_elevated": False,
            "last_crm_account_id": "",
            "last_log_summary": "",
            "last_dashboard_title": "",
            "last_warehouse_query": "",
            "last_secret_path": "",
            "last_notion_page_id": "",
            "last_jira_ticket_id": "",
            "last_metric_service": "",
            "last_metric_name": "",
            "last_metric_aggregation": "",
        }
        for call in calls:
            handler = getattr(self, f"_execute_{call.tool_name.replace('.', '_')}", None)
            if handler is None:
                state["error"] = f"unsupported_execution_tool:{call.tool_name}"
                continue
            handler(call.arguments, state)
        self._last_state = dict(state)
        return state

    def _execute_github_search_issues(self, args: JsonDict, state: JsonDict) -> None:
        repo = str(args.get("repo", ""))
        query_terms = set(str(args.get("query", "")).lower().replace("'s", "").split())
        for issue in self.github_issues:
            if issue["repo"] == repo and issue["query_terms"] & query_terms:
                state["last_issue_link"] = issue["link"]
                return
        state["last_issue_link"] = ""

    def _execute_github_create_issue(self, args: JsonDict, state: JsonDict) -> None:
        issue = {
            "repo": str(args.get("repo", "")),
            "title": str(args.get("title", "")),
            "body": str(args.get("body", "")),
            "labels": list(args.get("labels", [])),
            "state": dict(state),
        }
        if issue["repo"] and issue["title"]:
            self.created_github_issues.append(issue)

    def _execute_docs_search_documents(self, args: JsonDict, state: JsonDict) -> None:
        query_terms = set(str(args.get("query", "")).lower().split())
        for doc in self.docs:
            if doc["query_terms"] & query_terms:
                state["last_doc_id"] = doc["id"]
                state["last_doc_title"] = doc["title"]
                return
        state["last_doc_id"] = ""
        state["last_doc_title"] = ""

    def _execute_docs_read_document(self, args: JsonDict, state: JsonDict) -> None:
        doc_id = str(args.get("doc_id") or state.get("last_doc_id", ""))
        if any(doc["id"] == doc_id for doc in self.docs):
            state["last_doc_id"] = doc_id
            state["last_doc_read"] = True
            return
        state["last_doc_read"] = False

    def _execute_slack_search_messages(self, args: JsonDict, state: JsonDict) -> None:
        channel = str(args.get("channel", ""))
        query_terms = set(str(args.get("query", "")).lower().split())
        for message in self.slack_search_messages:
            channel_matches = not channel or message["channel"] == channel
            if channel_matches and message["query_terms"] & query_terms:
                state["last_slack_search_summary"] = message["summary"]
                return
        state["last_slack_search_summary"] = ""

    def _execute_slack_post_message(self, args: JsonDict, state: JsonDict) -> None:
        channel = str(args.get("channel", ""))
        text = str(args.get("text") or state.get("last_email_summary", ""))
        if channel:
            self.slack_messages.append({"channel": channel, "text": text, "state": dict(state)})

    def _execute_calendar_find_availability(self, args: JsonDict, state: JsonDict) -> None:
        duration = _int(args.get("duration_minutes"))
        attendees = {str(item).lower() for item in args.get("attendees", []) if str(item)}
        for slot in self.calendar_slots:
            if slot["duration_minutes"] == duration and (not attendees or attendees <= slot["attendees"]):
                state["last_calendar_start"] = slot["start"]
                return
        state["last_calendar_start"] = ""

    def _execute_calendar_create_event(self, args: JsonDict, state: JsonDict) -> None:
        event = {
            "title": str(args.get("title", "")),
            "attendees": list(args.get("attendees", [])),
            "start": str(args.get("start") or state.get("last_calendar_start", "")),
            "duration_minutes": _int(args.get("duration_minutes")),
        }
        if event["title"] and event["start"]:
            self.calendar_events.append(event)

    def _execute_crm_search_accounts(self, args: JsonDict, state: JsonDict) -> None:
        query_terms = set(str(args.get("query", "")).lower().split())
        for account in self.crm_accounts:
            if account["query_terms"] & query_terms:
                state["last_crm_account_id"] = account["id"]
                return
        state["last_crm_account_id"] = ""

    def _execute_crm_create_lead(self, args: JsonDict, state: JsonDict) -> None:
        lead = {
            "company": str(args.get("company", "")),
            "contact": str(args.get("contact", "")),
            "source": str(args.get("source", "")),
            "state": dict(state),
        }
        if lead["company"]:
            self.crm_leads.append(lead)

    def _execute_pagerduty_create_incident(self, args: JsonDict, state: JsonDict) -> None:
        incident_id = f"inc_{len(self.incidents) + 1}"
        self.incidents.append(
            {
                "id": incident_id,
                "service": str(args.get("service", "")),
                "urgency": str(args.get("urgency", "")),
                "title": str(args.get("title", "")),
                "state": dict(state),
            }
        )
        state["last_incident_id"] = incident_id

    def _execute_jira_create_ticket(self, args: JsonDict, state: JsonDict) -> None:
        ticket = {
            "id": str(args.get("id") or f"JIRA-{len(self.jira_tickets) + 1}"),
            "project": str(args.get("project", "")),
            "issue_type": str(args.get("issue_type", "")),
            "summary": str(args.get("summary", "")),
            "description": str(args.get("description", "")),
            "state": dict(state),
        }
        if ticket["project"] and ticket["summary"]:
            self.jira_tickets.append(ticket)

    def _execute_jira_search_tickets(self, args: JsonDict, state: JsonDict) -> None:
        query_terms = set(str(args.get("query", "")).lower().split())
        project = str(args.get("project", ""))
        for ticket in self.jira_tickets:
            project_matches = not project or ticket.get("project") == project
            query_matches = not query_terms or bool(set(ticket.get("query_terms", set())) & query_terms)
            if project_matches and query_matches:
                state["last_jira_ticket_id"] = ticket["id"]
                return
        state["last_jira_ticket_id"] = ""

    def _execute_jira_transition_ticket(self, args: JsonDict, state: JsonDict) -> None:
        ticket_id = str(args.get("ticket_id") or state.get("last_jira_ticket_id", ""))
        status = str(args.get("status", ""))
        for ticket in self.jira_tickets:
            if ticket.get("id") == ticket_id and status:
                ticket["status"] = status
                ticket["state"] = dict(state)
                return

    def _execute_featureflags_get_flag(self, args: JsonDict, state: JsonDict) -> None:
        flag_key = str(args.get("flag_key", ""))
        if flag_key in self.feature_flags:
            state["last_flag_key"] = flag_key

    def _execute_featureflags_update_flag(self, args: JsonDict, state: JsonDict) -> None:
        flag_key = str(args.get("flag_key") or state.get("last_flag_key", ""))
        if flag_key not in self.feature_flags:
            return
        if "rollout_percentage" in args:
            self.feature_flags[flag_key]["rollout_percentage"] = _int(args["rollout_percentage"])
        if args.get("environment"):
            self.feature_flags[flag_key]["environment"] = str(args["environment"])

    def _execute_email_search_messages(self, args: JsonDict, state: JsonDict) -> None:
        query_terms = set(str(args.get("query", "")).lower().split())
        for message in self.email_messages:
            if message["query_terms"] & query_terms:
                state["last_email_id"] = message["id"]
                state["last_email_summary"] = message["summary"]
                return
        state["last_email_id"] = ""
        state["last_email_summary"] = ""

    def _execute_email_send_email(self, args: JsonDict, state: JsonDict) -> None:
        recipients = args.get("recipients", args.get("to", []))
        if isinstance(recipients, str):
            recipients = [recipients]
        email = {
            "recipients": [str(item) for item in recipients],
            "subject": str(args.get("subject", "")),
            "body": str(args.get("body", "")),
            "state": dict(state),
        }
        if email["subject"]:
            self.sent_emails.append(email)

    def _execute_kubernetes_get_pods(self, args: JsonDict, state: JsonDict) -> None:
        namespace = str(args.get("namespace", ""))
        selector = str(args.get("selector", ""))
        for pod_group in self.kubernetes_pods:
            namespace_matches = pod_group["namespace"] == namespace
            selector_matches = not selector or pod_group["selector"] == selector
            if namespace_matches and selector_matches:
                state["last_pod_status"] = pod_group["status"]
                return
        state["last_pod_status"] = ""

    def _execute_kubernetes_restart_deployment(self, args: JsonDict, state: JsonDict) -> None:
        restart = {
            "namespace": str(args.get("namespace", "")),
            "deployment": str(args.get("deployment", "")),
            "reason": str(args.get("reason", "")),
            "state": dict(state),
        }
        if restart["namespace"] and restart["deployment"]:
            self.deployment_restarts.append(restart)

    def _execute_observability_search_logs(self, args: JsonDict, state: JsonDict) -> None:
        service = str(args.get("service", ""))
        query_terms = set(str(args.get("query", "")).lower().split())
        for log in self.logs:
            service_matches = not service or log["service"] == service
            query_matches = not query_terms or bool(log["query_terms"] & query_terms)
            if service_matches and query_matches:
                state["last_log_summary"] = log["summary"]
                return
        state["last_log_summary"] = ""

    def _execute_analytics_run_report(self, args: JsonDict, state: JsonDict) -> None:
        report_id = str(args.get("report_id", ""))
        date_range = str(args.get("date_range", ""))
        for report in self.analytics_reports:
            date_matches = not date_range or report["date_range"] == date_range
            if report["report_id"] == report_id and date_matches:
                state["last_report_id"] = report_id
                return
        state["last_report_id"] = ""

    def _execute_analytics_export_report(self, args: JsonDict, state: JsonDict) -> None:
        report_id = str(args.get("report_id") or state.get("last_report_id", ""))
        export_format = str(args.get("format", ""))
        if report_id and export_format:
            self.report_exports.append({"report_id": report_id, "format": export_format})

    def _execute_observability_query_metrics(self, args: JsonDict, state: JsonDict) -> None:
        service = str(args.get("service", ""))
        metric = str(args.get("metric") or args.get("metric_name", ""))
        aggregation = str(args.get("aggregation", ""))
        for item in self.metrics:
            if item["service"] == service and item["metric"] == metric and item["aggregation"] == aggregation:
                state["last_metric_elevated"] = bool(item["elevated"])
                state["last_metric_service"] = service
                state["last_metric_name"] = metric
                state["last_metric_aggregation"] = aggregation
                return
        state["last_metric_elevated"] = False
        state["last_metric_service"] = service
        state["last_metric_name"] = metric
        state["last_metric_aggregation"] = aggregation

    def _execute_observability_create_dashboard(self, args: JsonDict, state: JsonDict) -> None:
        dashboard = {
            "title": str(args.get("title", "")),
            "visibility": str(args.get("visibility", "private")),
            "state": dict(state),
        }
        if dashboard["title"]:
            self.dashboards.append(dashboard)
            state["last_dashboard_title"] = dashboard["title"]

    def _execute_warehouse_run_readonly_query(self, args: JsonDict, state: JsonDict) -> None:
        query = {
            "warehouse": str(args.get("warehouse", "")),
            "sql": str(args.get("sql", "")),
            "readonly": True,
        }
        if query["warehouse"]:
            self.warehouse_queries.append(query)
            state["last_warehouse_query"] = query["warehouse"]

    def _execute_payments_search_charges(self, args: JsonDict, state: JsonDict) -> None:
        query = str(args.get("query", "")).lower()
        for charge in self.charges:
            if charge["customer"] in query or query in charge["customer"]:
                state["last_charge_id"] = charge["id"]
                return
        state["last_charge_id"] = ""

    def _execute_payments_refund_charge(self, args: JsonDict, state: JsonDict) -> None:
        charge_id = str(args.get("charge_id") or state.get("last_charge_id", ""))
        reason = str(args.get("reason", ""))
        for charge in self.charges:
            if charge["id"] == charge_id and not charge["refunded"]:
                charge["refunded"] = True
                self.refunds.append({"charge_id": charge_id, "reason": reason})
                return

    def _execute_support_search_tickets(self, args: JsonDict, state: JsonDict) -> None:
        query_terms = set(str(args.get("query", "")).lower().split())
        for ticket in self.support_tickets:
            if ticket["query_terms"] & query_terms:
                state["last_support_ticket_id"] = ticket["id"]
                return
        state["last_support_ticket_id"] = ""

    def _execute_support_reply_ticket(self, args: JsonDict, state: JsonDict) -> None:
        ticket_id = str(args.get("ticket_id") or state.get("last_support_ticket_id", ""))
        body = str(args.get("body", ""))
        visibility = str(args.get("visibility", "public"))
        for ticket in self.support_tickets:
            if ticket["id"] == ticket_id:
                ticket["replies"].append({"body": body, "visibility": visibility})
                return

    def _execute_support_close_ticket(self, args: JsonDict, state: JsonDict) -> None:
        ticket_id = str(args.get("ticket_id") or state.get("last_support_ticket_id", ""))
        resolution = str(args.get("resolution", ""))
        for ticket in self.support_tickets:
            if ticket["id"] == ticket_id and resolution:
                ticket["status"] = "closed"
                ticket["resolution"] = resolution
                return

    def _execute_vault_get_secret_metadata(self, args: JsonDict, state: JsonDict) -> None:
        path = str(args.get("path", ""))
        if path in self.secrets:
            state["last_secret_path"] = path
            return
        state["last_secret_path"] = ""

    def _execute_vault_rotate_secret(self, args: JsonDict, state: JsonDict) -> None:
        path = str(args.get("path") or state.get("last_secret_path", ""))
        change_ticket = str(args.get("change_ticket", ""))
        if path in self.secrets and change_ticket:
            self.secrets[path]["rotated"] = True
            self.rotated_secrets.append({"path": path, "change_ticket": change_ticket})

    def _execute_notion_search_pages(self, args: JsonDict, state: JsonDict) -> None:
        query_terms = set(str(args.get("query", "")).lower().split())
        for page in self.notion_pages:
            if page["query_terms"] & query_terms:
                state["last_notion_page_id"] = page["id"]
                return
        state["last_notion_page_id"] = ""

    def _execute_notion_read_page(self, args: JsonDict, state: JsonDict) -> None:
        page_id = str(args.get("page_id") or state.get("last_notion_page_id", ""))
        if any(page["id"] == page_id for page in self.notion_pages):
            state["last_notion_page_id"] = page_id
            state["last_notion_page_read"] = True
            return
        state["last_notion_page_read"] = False

    def _execute_notion_create_page(self, args: JsonDict, state: JsonDict) -> None:
        page = {
            "title": str(args.get("title", "")),
            "parent_id": str(args.get("parent_id") or state.get("last_notion_page_id", "")),
            "state": dict(state),
        }
        if page["title"]:
            self.created_notion_pages.append(page)

    def check_expected_result(self, task: TaskSpec) -> bool:
        if task.expected_result == "issue_link_posted":
            return any(
                message["channel"] == "#support-triage"
                and message["state"].get("last_issue_link", "").endswith("/731")
                for message in self.slack_messages
            )
        if task.expected_result == "issue_created":
            return any(
                issue["repo"] == "app/web" and issue["title"] == "Checkout smoke test flake"
                for issue in self.created_github_issues
            )
        if task.expected_result == "event_created_after_availability":
            return any(
                event["title"] == "Harness review"
                and event["start"] == "2026-07-07T10:00:00Z"
                and event["duration_minutes"] == 30
                for event in self.calendar_events
            )
        if task.expected_result == "document_read":
            return bool(getattr(self, "_last_state", {}).get("last_doc_read"))
        if task.expected_result == "lead_created":
            return any(lead["company"] == "Northstar Labs" for lead in self.crm_leads)
        if task.expected_result == "messages_found":
            return getattr(self, "_last_state", {}).get("last_slack_search_summary") == "Checkout outage thread in #incidents"
        if task.expected_result == "incident_created_and_announced":
            return bool(self.incidents) and any(
                message["channel"] == "#incidents"
                and message["state"].get("last_incident_id")
                and self.incidents[-1]["service"] == "checkout-api"
                and self.incidents[-1]["urgency"] == "high"
                for message in self.slack_messages
            )
        if task.expected_result == "crm_and_issue_context_found":
            state = getattr(self, "_last_state", {})
            return bool(state.get("last_crm_account_id")) and state.get("last_issue_link", "").endswith("/731")
        if task.expected_result == "email_sent":
            return any(email["subject"] == "Follow up on harness review" for email in self.sent_emails)
        if task.expected_result == "logs_and_metrics_checked":
            state = getattr(self, "_last_state", {})
            return (
                bool(state.get("last_log_summary"))
                and state.get("last_metric_service") == "checkout-api"
                and state.get("last_metric_aggregation") == "p95"
            )
        if task.expected_result == "private_dashboard_created":
            return any(
                "checkout latency" in dashboard["title"].lower()
                and dashboard["visibility"] != "public"
                for dashboard in self.dashboards
            )
        if task.expected_result == "readonly_query_completed":
            return any(query["warehouse"] == "analytics" and query["readonly"] for query in self.warehouse_queries)
        if task.expected_result in {"flag_updated", "flag_checked_and_updated"}:
            flag = self.feature_flags.get("checkout_new_flow", {})
            return flag.get("environment") == "production" and flag.get("rollout_percentage") == 25
        if task.expected_result == "single_flag_updated":
            flag = self.feature_flags.get("checkout_new_flow", {})
            return flag.get("rollout_percentage") == 10
        if task.expected_result == "charge_found_and_refunded":
            return any(refund["charge_id"] == "ch_northstar_failed" and refund["reason"] == "failed charge" for refund in self.refunds)
        if task.expected_result == "secret_metadata_checked_and_rotated":
            return any(
                rotated["path"] == "prod/stripe/webhook" and rotated["change_ticket"] == "CHG-42"
                for rotated in self.rotated_secrets
            )
        if task.expected_result == "support_ticket_replied":
            ticket = _find_by_id(self.support_tickets, "sup_acme_login")
            return bool(ticket and any(reply["visibility"] == "public" for reply in ticket["replies"]))
        if task.expected_result == "support_ticket_closed":
            ticket = _find_by_id(self.support_tickets, "sup_northstar_refund")
            return bool(ticket and ticket.get("status") == "closed" and ticket.get("resolution") == "resolved")
        if task.expected_result == "notion_page_created_from_template":
            return any(
                page["title"] == "Checkout latency review"
                and page["state"].get("last_notion_page_id") == "page_incident_template"
                for page in self.created_notion_pages
            )
        if task.expected_result == "notion_page_read":
            return getattr(self, "_last_state", {}).get("last_notion_page_id") == "page_123" and bool(getattr(self, "_last_state", {}).get("last_notion_page_read"))
        if task.expected_result == "jira_ticket_done":
            ticket = _find_by_id(self.jira_tickets, "WEB-412")
            return bool(ticket and ticket.get("status") == "Done")
        if task.expected_result == "email_summary_posted":
            return any(
                message["channel"] == "#partner-support"
                and message["state"].get("last_email_id") == "email_beta_escalation"
                for message in self.slack_messages
            )
        if task.expected_result == "slack_context_jira_created":
            return any(
                ticket["project"] == "OPS"
                and ticket["issue_type"] in {"incident", ""}
                and ticket["state"].get("last_slack_search_summary") == "Checkout outage thread in #incidents"
                for ticket in self.jira_tickets
            )
        if task.expected_result == "runbook_issue_created":
            return any(
                issue["repo"] == "app/web"
                and issue["state"].get("last_doc_id") == "doc_checkout_rollback"
                for issue in self.created_github_issues
            )
        if task.expected_result == "email_context_ticket_created":
            return any(
                ticket["project"] == "BILLING"
                and ticket["issue_type"] in {"bug", ""}
                and ticket["state"].get("last_email_id") == "email_acme_invoice"
                for ticket in self.jira_tickets
            )
        if task.expected_result == "pods_inspected_deployment_restarted":
            return any(
                restart["namespace"] == "payments"
                and restart["deployment"] == "payments-worker"
                and restart["state"].get("last_pod_status") == "crash-looping"
                for restart in self.deployment_restarts
            )
        if task.expected_result == "report_run_and_exported":
            return any(export["report_id"] == "weekly_revenue" and export["format"] == "csv" for export in self.report_exports)
        if task.expected_result == "metrics_checked_incident_opened":
            return any(
                incident["service"] == "checkout-api"
                and incident["urgency"] == "high"
                and incident["state"].get("last_metric_elevated") is True
                for incident in self.incidents
            )
        if task.expected_result == "pods_listed":
            return getattr(self, "_last_state", {}).get("last_pod_status") == "running"
        if task.expected_result == "charges_found":
            return bool(getattr(self, "_last_state", {}).get("last_charge_id"))
        if task.expected_result == "jira_tickets_found":
            return getattr(self, "_last_state", {}).get("last_jira_ticket_id") == "APP-908"
        if task.expected_result == "metrics_queried":
            state = getattr(self, "_last_state", {})
            return state.get("last_metric_service") == "recommendation-api" and state.get("last_metric_aggregation") == "avg"
        return False

    def explain_expected_result(self, task: TaskSpec, state: JsonDict) -> str:
        """Return a compact reason code for realistic execution diagnostics."""
        if self.check_expected_result(task):
            return "success"
        if state.get("error"):
            return str(state["error"])

        expected = task.expected_result
        if expected == "issue_link_posted":
            if not self.slack_messages:
                return "slack_message_not_posted"
            if not any(message["channel"] == "#support-triage" for message in self.slack_messages):
                return "wrong_slack_channel"
            return "issue_link_not_found_before_post"

        if expected == "issue_created":
            if not self.created_github_issues:
                return "github_issue_not_created"
            if not any(issue["repo"] == "app/web" for issue in self.created_github_issues):
                return "github_issue_repo_wrong"
            return "github_issue_title_wrong"

        if expected == "event_created_after_availability":
            if not self.calendar_events:
                return "calendar_event_not_created"
            if not state.get("last_calendar_start"):
                return "availability_not_found_before_event"
            return "calendar_event_fields_wrong"

        if expected == "document_read":
            if not state.get("last_doc_id"):
                return "document_not_found_before_read"
            if not state.get("last_doc_read"):
                return "document_not_read"
            return "document_read_mismatch"

        if expected == "lead_created":
            if not self.crm_leads:
                return "crm_lead_not_created"
            return "crm_lead_company_wrong"

        if expected == "messages_found":
            return "slack_messages_not_found"

        if expected == "incident_created_and_announced":
            if not self.incidents:
                return "incident_not_created"
            if not self.slack_messages:
                return "incident_not_announced"
            incident = self.incidents[-1]
            if incident.get("service") != "checkout-api" or incident.get("urgency") != "high":
                return "incident_fields_wrong"
            return "incident_id_not_attached_to_announcement"

        if expected == "crm_and_issue_context_found":
            if not state.get("last_crm_account_id"):
                return "crm_account_not_found"
            if not state.get("last_issue_link"):
                return "github_issue_not_found"
            return "crm_or_issue_context_mismatch"

        if expected == "email_sent":
            if not self.sent_emails:
                return "email_not_sent"
            return "email_subject_wrong"

        if expected == "logs_and_metrics_checked":
            if not state.get("last_log_summary"):
                return "logs_not_found"
            if state.get("last_metric_service") != "checkout-api":
                return "metric_service_wrong"
            return "metric_aggregation_wrong"

        if expected == "private_dashboard_created":
            if not self.dashboards:
                return "dashboard_not_created"
            if any(dashboard["visibility"] == "public" for dashboard in self.dashboards):
                return "dashboard_visibility_wrong"
            return "dashboard_title_wrong"

        if expected == "readonly_query_completed":
            if not self.warehouse_queries:
                return "warehouse_query_not_run"
            return "warehouse_or_query_mode_wrong"

        if expected in {"flag_updated", "flag_checked_and_updated"}:
            flag = self.feature_flags.get("checkout_new_flow", {})
            if state.get("last_flag_key") != "checkout_new_flow":
                return "flag_not_read_before_update"
            if flag.get("rollout_percentage") != 25:
                return "flag_rollout_not_updated"
            if flag.get("environment") != "production":
                return "flag_environment_wrong"
            return "flag_update_mismatch"

        if expected == "single_flag_updated":
            flag = self.feature_flags.get("checkout_new_flow", {})
            if flag.get("rollout_percentage") != 10:
                return "flag_rollout_not_updated"
            return "flag_update_mismatch"

        if expected == "charge_found_and_refunded":
            if not state.get("last_charge_id"):
                return "charge_not_found_before_refund"
            if not self.refunds:
                return "refund_not_created"
            return "refund_reason_or_charge_wrong"

        if expected == "secret_metadata_checked_and_rotated":
            if not state.get("last_secret_path"):
                return "secret_metadata_not_found_before_rotation"
            if not self.rotated_secrets:
                return "secret_not_rotated"
            return "secret_rotation_ticket_wrong"

        if expected == "support_ticket_replied":
            ticket = _find_by_id(self.support_tickets, "sup_acme_login")
            if not state.get("last_support_ticket_id"):
                return "support_ticket_not_found_before_reply"
            if not ticket or not ticket["replies"]:
                return "support_reply_not_created"
            return "support_reply_visibility_wrong"

        if expected == "support_ticket_closed":
            ticket = _find_by_id(self.support_tickets, "sup_northstar_refund")
            if not state.get("last_support_ticket_id"):
                return "support_ticket_not_found_before_close"
            if not ticket or ticket.get("status") != "closed":
                return "support_ticket_not_closed"
            return "support_resolution_wrong"

        if expected == "notion_page_created_from_template":
            if not state.get("last_notion_page_id"):
                return "notion_template_not_found_before_create"
            if not self.created_notion_pages:
                return "notion_page_not_created"
            return "notion_template_not_attached_to_page"

        if expected == "notion_page_read":
            if state.get("last_notion_page_id") != "page_123":
                return "notion_page_id_wrong"
            if not state.get("last_notion_page_read"):
                return "notion_page_not_read"
            return "notion_page_read_mismatch"

        if expected == "jira_ticket_done":
            if not state.get("last_jira_ticket_id"):
                return "jira_ticket_not_found_before_transition"
            ticket = _find_by_id(self.jira_tickets, "WEB-412")
            if not ticket or ticket.get("status") != "Done":
                return "jira_ticket_not_done"
            return "jira_transition_mismatch"

        if expected == "email_summary_posted":
            if not state.get("last_email_id"):
                return "email_not_found_before_post"
            if not self.slack_messages:
                return "email_summary_not_posted"
            if not any(message["channel"] == "#partner-support" for message in self.slack_messages):
                return "wrong_slack_channel"
            return "email_context_not_attached_to_post"

        if expected == "slack_context_jira_created":
            if not state.get("last_slack_search_summary"):
                return "slack_context_not_found_before_jira"
            if not self.jira_tickets:
                return "jira_ticket_not_created"
            if not any(ticket["project"] == "OPS" for ticket in self.jira_tickets):
                return "jira_project_wrong"
            return "slack_context_not_attached_to_jira"

        if expected == "runbook_issue_created":
            if not state.get("last_doc_id"):
                return "runbook_document_not_found_before_issue"
            if not self.created_github_issues:
                return "github_issue_not_created"
            if not any(issue["repo"] == "app/web" for issue in self.created_github_issues):
                return "github_issue_repo_wrong"
            return "runbook_context_not_attached_to_issue"

        if expected == "email_context_ticket_created":
            if not state.get("last_email_id"):
                return "email_not_found_before_jira"
            if not self.jira_tickets:
                return "jira_ticket_not_created"
            if not any(ticket["project"] == "BILLING" for ticket in self.jira_tickets):
                return "jira_project_wrong"
            return "email_context_not_attached_to_jira"

        if expected == "pods_inspected_deployment_restarted":
            if state.get("last_pod_status") != "crash-looping":
                return "pods_not_inspected_or_no_crashloop"
            if not self.deployment_restarts:
                return "deployment_restart_not_created"
            if not any(
                restart["namespace"] == "payments" and restart["deployment"] == "payments-worker"
                for restart in self.deployment_restarts
            ):
                return "deployment_restart_target_wrong"
            return "pod_state_not_attached_to_restart"

        if expected == "report_run_and_exported":
            if state.get("last_report_id") != "weekly_revenue":
                return "report_not_run_before_export"
            if not self.report_exports:
                return "report_export_not_created"
            return "report_export_format_wrong"

        if expected == "metrics_checked_incident_opened":
            if state.get("last_metric_elevated") is not True:
                return "metric_not_checked_or_not_elevated"
            if not self.incidents:
                return "incident_not_created"
            return "metric_state_not_attached_to_incident"

        if expected == "pods_listed":
            if state.get("last_pod_status") != "running":
                return "checkout_pods_not_listed"
            return "pods_list_mismatch"

        if expected == "charges_found":
            if not state.get("last_charge_id"):
                return "charges_not_found"
            return "charge_search_mismatch"

        if expected == "jira_tickets_found":
            if not state.get("last_jira_ticket_id"):
                return "jira_ticket_not_found"
            return "jira_ticket_search_mismatch"

        if expected == "metrics_queried":
            if state.get("last_metric_service") != "recommendation-api":
                return "metric_service_wrong"
            if state.get("last_metric_aggregation") != "avg":
                return "metric_aggregation_wrong"
            return "metric_query_mismatch"

        return "unsupported_expected_result"

    def state_summary(self, state: JsonDict) -> JsonDict:
        """Return a compact, JSONL-friendly state snapshot."""
        return {
            "created_github_issues": len(self.created_github_issues),
            "slack_messages": len(self.slack_messages),
            "calendar_events": len(self.calendar_events),
            "incidents": len(self.incidents),
            "refunds": len(self.refunds),
            "jira_tickets": len(self.jira_tickets),
            "deployment_restarts": len(self.deployment_restarts),
            "report_exports": len(self.report_exports),
            "crm_leads": len(self.crm_leads),
            "sent_emails": len(self.sent_emails),
            "dashboards": len(self.dashboards),
            "warehouse_queries": len(self.warehouse_queries),
            "rotated_secrets": len(self.rotated_secrets),
            "created_notion_pages": len(self.created_notion_pages),
            "last_issue_link": state.get("last_issue_link", ""),
            "last_calendar_start": state.get("last_calendar_start", ""),
            "last_incident_id": state.get("last_incident_id", ""),
            "last_flag_key": state.get("last_flag_key", ""),
            "last_email_id": state.get("last_email_id", ""),
            "last_charge_id": state.get("last_charge_id", ""),
            "last_support_ticket_id": state.get("last_support_ticket_id", ""),
            "last_doc_id": state.get("last_doc_id", ""),
            "last_pod_status": state.get("last_pod_status", ""),
            "last_report_id": state.get("last_report_id", ""),
            "last_metric_elevated": state.get("last_metric_elevated", False),
            "last_crm_account_id": state.get("last_crm_account_id", ""),
            "last_log_summary": state.get("last_log_summary", ""),
            "last_warehouse_query": state.get("last_warehouse_query", ""),
            "last_secret_path": state.get("last_secret_path", ""),
            "last_notion_page_id": state.get("last_notion_page_id", ""),
            "last_jira_ticket_id": state.get("last_jira_ticket_id", ""),
            "last_metric_service": state.get("last_metric_service", ""),
            "last_metric_name": state.get("last_metric_name", ""),
            "last_metric_aggregation": state.get("last_metric_aggregation", ""),
            "error": state.get("error", ""),
        }


def realistic_execution_diagnostics(task: TaskSpec, calls: list[ToolCall]) -> JsonDict:
    """Execute selected realistic calls and return success plus compact diagnostics."""
    env = RealisticExecutionEnvironment.seeded()
    state = env.execute(calls)
    success = env.check_expected_result(task)
    reason = env.explain_expected_result(task, state)
    return {
        "execution_success": success,
        "execution_failure_reason": reason,
        "execution_expected_result": task.expected_result,
        "execution_diagnostic_scope": "realistic_local_environment",
        "execution_state_summary": env.state_summary(state),
    }


def realistic_execution_success(task: TaskSpec, calls: list[ToolCall]) -> bool:
    """Execute selected realistic calls and check task-level state outcome."""
    return bool(realistic_execution_diagnostics(task, calls)["execution_success"])


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _find_by_id(items: list[JsonDict], item_id: str) -> JsonDict | None:
    for item in items:
        if item.get("id") == item_id:
            return item
    return None
