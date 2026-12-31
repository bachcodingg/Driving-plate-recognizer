# Pilot offer: plate reader for one car park

**For:** car parks with 1 to 4 lanes and mainly Chinese blue or green plates. Other countries follow [`expansion_plan.md`](expansion_plan.md).

**What you get:** software on a PC at your site that reads plates, decides clear cases, and sends unclear ones to your staff. Pictures stay on site. No GPU is needed.

| Weeks | Phase | What happens |
|---|---|---|
| 0 | Setup | Camera check, installation, signs and DPIA (templates in [`privacy.md`](privacy.md)) |
| 1 to 2 | **Shadow mode** | The system reads and logs. Your staff open the gate as before. Every decision is compared with theirs. |
| 3 | Review | We show the results. You decide whether to go live. |
| 4 to 7 | **Live** | The system opens for registered plates. Staff handle the rest and can always override. |

**Success criteria**

| Measure | Lab result on 7,600 photos | Pilot target |
|---|---|---|
| Automatic decisions that are correct | 99.5% (95% CI 99.3 to 99.6) | at least 99.5% |
| Cars decided without staff | 85.6% | at least 90% |
| Trigger to decision, p95 | 164 ms on a laptop CPU | under 800 ms |

**What is not proven yet.** The lab photos come from one region of China and are single pictures. No live camera has been tested. Shadow mode exists to measure that before the gate depends on it. Blurred pictures are the weakest case (98.5% of automatic decisions correct).

**We need from you:** one camera view per lane (plates at least 100 px wide), a PC with 4 cores and 4 GB of memory, a contact person, and a data protection contact.

**Price:** [to be set after the customer interviews]. **Exit:** stop at any time; your data stays with you.
