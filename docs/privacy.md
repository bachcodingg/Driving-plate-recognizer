# Privacy pack for the site operator

Working templates written by the developers, **not legal advice**. Have a lawyer or data protection officer check them before going live. Text in [brackets] is for the operator to fill in.

## 1. Who does what

The car-park operator decides why and how plates are read, so the operator is normally the controller. The software runs on the operator's own machine, and nothing is sent to us. If we get access for support, a processing agreement is needed first.

## 2. What is stored

| Data | Where | How long |
|---|---|---|
| Plate, time, lane, confidence, decision | `events` table | `PLATE_RETENTION_DAYS` (default 30) |
| Picture of the plate only, not the car or people | `events` table | the same; none with `PLATE_STORE_CROPS=0` |
| **Unresolved reviews** | `events` table | **kept until an operator resolves them**, so work through the queue daily |
| Registered plates, label, validity dates | `allowlist` table | until removed; remove expired entries |
| Who changed what (can name plates) | `audit` table | `PLATE_AUDIT_RETENTION_DAYS` (default 365) |

The full camera picture is processed in memory and not stored. **Backups and webhook receivers hold copies** that this software cannot delete: give them their own retention period. The database is not encrypted, so use disk encryption on the machine.

30 days is a software default, not a legally approved period. Choose the shortest period that serves the purpose.

## 3. Lawful basis: options to check

**EU (GDPR Art. 6)**

| Situation | Candidate basis | Watch out for |
|---|---|---|
| Residents or staff with a contract that includes parking | Contract, Art. 6(1)(b) | Covers only what the contract needs |
| Access control on private property | Legitimate interests, Art. 6(1)(f) | Needs a written balancing test and a right to object |
| Everyone who drives past | Usually none | Aim the camera so public roads and other people's land are not captured |

Supervisory authorities have acted against plate capture in car parks: in 2025 the Austrian authority was reported to have prohibited it at more than 350 sites of one operator that could not show a legal basis ([report](https://borncity.com/news/parkplatz-ueberwachung-datenschutz-wird-zum-stolperstein/)). German authorities have not taken one uniform position ([overview](https://www.dr-datenschutz.de/erhebung-von-autokennzeichen-auf-parkplaetzen-ganz-deutschland/)).

**China (PIPL).** Candidate bases are separate consent, or necessity for a contract with the person. Cameras in public places additionally need a public-security purpose and clear signs (Art. 26). Confirm with a Chinese lawyer.

## 4. DPIA template

1. **Purpose:** [e.g. open the barrier for registered residents]. Not used for: [e.g. tracking visits, marketing].
2. **Necessity:** why a card, a remote or an intercom is not enough: [...]
3. **Data and people:** see section 2. About [n] vehicles a day; groups: [residents, visitors, staff].
4. **Recipients:** [none / parking management system through the webhook].
5. **Risks and measures:**

| Risk | Measure in the product | Left for the operator |
|---|---|---|
| Wrong read opens or refuses | Uncertain reads go to a person; error rates are in the model card | Intercom; staff who can override |
| Movement profile of a person | Automatic deletion; no analytics per person | Short retention; limit who can search |
| Unauthorised access | Console accounts, API keys, audit log | Firewall, HTTPS proxy, disk encryption, leavers' accounts removed |
| Reuse for another purpose | Data stays on site | Written rule on who may export, and why |
| Training on reviewed reads | Export runs only when started by hand | A legal basis before any export |

6. **Result:** remaining risk [low / medium / high]; DPO opinion [...]; decision, date and signature [...].

## 5. Sign at the entrance

Place it where drivers can still turn around.

> **Automatic number plate recognition**
> [Operator, address, contact] reads number plates here to [control access].
> Legal basis: [Art. 6(1)(f) GDPR, protection of private property].
> Plates are deleted after [n] days. You have the right to access, erasure and objection, and to complain to a supervisory authority.
> Data protection officer: [contact]. Full notice: [URL / QR code].

> **Automatische Kennzeichenerfassung**
> [Betreiber, Anschrift, Kontakt] erfasst hier Kfz-Kennzeichen zum Zweck der [Zufahrtskontrolle].
> Rechtsgrundlage: [Art. 6 Abs. 1 lit. f DSGVO, Schutz des Privatgeländes].
> Löschung nach [n] Tagen. Sie haben das Recht auf Auskunft, Löschung und Widerspruch sowie auf Beschwerde bei einer Aufsichtsbehörde.
> Datenschutzbeauftragte Person: [Kontakt]. Vollständige Hinweise: [URL / QR-Code].

## 6. Access and deletion requests

1. Check that the person is entitled to the plate, for example with the vehicle registration. Do not store a copy.
2. **Access:** `GET /v1/events?plate=<plate>`. The search also finds longer plates that contain the text, so remove other people's rows.
3. **Deletion:**
   ```bash
   curl -X DELETE -H "X-API-Key: $KEY" -H "X-Operator: <your name>" \
        "http://localhost:8000/v1/plates/<plate>?include_allowlist=true"
   ```
   This deletes every event and picture stored under that plate, including unresolved reviews. It also masks the plate in the audit log and in other cars' events. Leave out `include_allowlist` to keep the registration.

   Check the answer: `"traces_removed": true` means the database file was rebuilt, so no old copy is left in it. If it is `false`, the database was busy: send the request again. Automatic deletion after the retention period removes the entries but does not rebuild the file each time, so fragments can stay in unused space until the next rebuild. Disk encryption covers that case.
   Germany, Vietnam and USA: type the plate with its gap or state. The answer then also has `similar_events`, the numbers of events with the same characters but another or no gap or state. They can belong to someone else, so nothing is deleted there. Look at each one. If a misread event is this car, delete it by the text it was read as.
4. Delete the plate from backups and webhook receivers too, or note when those copies expire.
5. A misread event is stored under the wrong plate and will not be found. Search by time as well if the person names one.
6. Record the request and the date of the answer, without the plate. The audit log keeps an `erase_plate` entry with counts only.
