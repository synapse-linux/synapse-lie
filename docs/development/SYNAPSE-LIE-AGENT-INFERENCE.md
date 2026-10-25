<!-- SPDX-License-Identifier: MIT -->
# Inferenza e connessioni di lie-agent

La direzione confermata il 23 ottobre 2026 è **lie-agent in C17, plugin TypeScript e due modi di accesso all'inferenza**. Quando agente e motore sono integrati, lie-agent usa direttamente LIE nello stesso processo. Quando il motore è separato, lie-agent usa un server d'inferenza locale o remoto. La separazione riguarda il motore: un SDK o un server per controllare l'agente è un'altra interfaccia.

L'interfaccia comune usa una struct C con puntatori a funzione e un contesto opaco. Le estensioni proposte comprendono gRPC per il server LIE, scoperta mDNS di agenti e server, e Server-Sent Events per osservare il runtime reattivo. Sono contratti da implementare sopra le basi esistenti, con capacità negoziate per backend e modello.

Il [piano di sviluppo e prima distribuzione](SYNAPSE-LIE-AGENT-PLAN.md) organizza questi contratti in fasi e gate. La proposta 0.1.0-alpha.1 comprende accesso diretto e HTTP, plugin TypeScript, codemode e **MCP client**; gRPC avanzato e discovery continua seguono nella fase 0.2. Per decisione del 24 ottobre 2026, lie-agent come server MCP è escluso dal perimetro attuale.

La gestione interattiva delle sessioni usa **tmux**, come richiesto il 24 ottobre: il processo prosegue dopo la chiusura della shell e l'avvio nella stessa cartella mostra le sessioni del progetto, distinguendo stato del lavoro e client collegati. Ogni worktree conserva la propria identità. Il nuovo attach mantiene lo stesso processo; il recupero dopo la sua terminazione usa invece il journal. Questa scelta vale sia per LIE diretto sia per HTTP e lascia scheduling numerico e ammissione delle risorse al motore.

## Due modi di accesso e un solo ciclo dell'agente

```mermaid
flowchart LR
    TS[Plugin TypeScript] <--> A[lie-agent C17]
    A <--> I[Contratto di inferenza]
    I <--> N[Adapter nativo C]
    I <--> S[Adapter server]
    N <--> L[Core LIE nello stesso processo]
    S <--> R[Server di inferenza separato via HTTP o gRPC]
```

Il ciclo, la storia, i tool e le autorizzazioni dell'agente restano comuni. Il runtime dei plugin è distinto dal modo di accesso al modello: un plugin TypeScript deve poter usare lo stesso SDK in entrambi i modi, senza conoscere puntatori del modello o gestire la KV.

| Aspetto | LIE diretto | Server d'inferenza |
| --- | --- | --- |
| Confine | Chiamate C al core condiviso; nessun HTTP obbligatorio tra agente e motore. | Richieste al protocollo del server; può essere sullo stesso host o remoto. |
| Proprietario numerico | Il proprietario del device già previsto dal core LIE. L'agente non esegue forward sul proprio thread. | Il server possiede modello, code e risorse numeriche. |
| Funzioni comuni | Richiesta, stream, reasoning e tool call quando supportati, usage e richiesta di cancellazione. | Stesso contratto semantico dell'agente, adattato alle capacità effettive dell'endpoint. |
| Sessione e KV | Opzioni del backend selezionato: riuso residente, checkpoint e restore solo dove implementati e qualificati. | Un endpoint generico non garantisce handle di sessione numerica, export KV o restore. Estensioni LIE richiedono un contratto esplicito. |
| Chiusura | Retirement del lavoro posseduto prima del riuso o rilascio della sessione. | Fine dello stream e rilascio sul server sono fatti distinti; il secondo richiede conferma quando disponibile. |
| Funzione non disponibile | Rifiuto o percorso di ricostruzione dichiarato dal contratto. | Nessuna equivalenza dedotta dal solo formato OpenAI-compatible o dal fatto che il server sia locale. |

Cambiare modello o passare fra i due modi può mantenere la storia dell'agente, ma non implica trasferibilità della KV. Il ripristino va ammesso contro identità, rappresentazione e configurazione del backend. Il journal non dipende dalla presenza di un checkpoint numerico.

La ripresa esatta di una generazione richiede anche uno stato coerente di sampler/RNG, token pendente e frontiera di esecuzione. Il checkpoint del solo prefisso permette ricostruzione o continuazione secondo il suo contratto; non promette gli stessi token futuri o il ripristino di effetti esterni.

## Contratti LIE da usare come base

- [`lie/core.h`](../../include/lie/core.h): ammissione delle richieste, job, proprietario del device e snapshot di scheduling/preparazione/diagnostica.
- [`lie/events.h`](../../include/lie/events.h) e [`core_event_client.c`](../../src/core_event_client.c): stream semantico di testo, reasoning, tool e chiusura, con domanda e rilascio degli eventi.
- [`lie/generation.h`](../../include/lie/generation.h): esecuzione asincrona interna, crediti, ticket e retirement, indipendenti da HTTP. Non è da esporre direttamente ai plugin.
- [`lie/live_session.h`](../../include/lie/live_session.h): controllo del prefisso fisico e rebind delle sequenze residenti dove supportato.
- [`lie/state.h`](../../include/lie/state.h): stato di prefisso e descrittori posseduti dal core; il contratto dichiara che non è exact generation resume o un formato disco universale.
- [Stato e cache](../reference/STATE.md): capacità condizionate dal provider, dal modello e dal tipo di richiesta; un provider senza supporto non acquisisce automaticamente le capacità Qwen.
- [API del runtime](../reference/OPENAI-REACTIVE.md): superficie server esistente e relativi limiti. Non tutte le funzioni del core sono già esposte dal protocollo.

Questi sono contratti presenti nel checkout di studio, non un nuovo SDK lie-agent già implementato. Non occorre creare un secondo scheduler del motore o importare tipi di un provider nel runtime dell'agente.

## Capacità da dichiarare per ogni adapter

La proposta è descrivere separatamente capacità di generazione, gestione dello stato e osservabilità. Lo stream dovrebbe distinguere testo, reasoning, tool provvisori e completati, usage, errore e chiusura. Il completamento valido del turno governa l'esecuzione dei tool; un frammento JSON parsabile non basta.

Riuso del prefisso, checkpoint, restore, preflight dei token, annullamento con conferma del retirement e diagnostica della cache sono capacità opzionali. Ogni risultato deve distinguere supporto, dato osservato, stima e indisponibilità. Un dato assente non è zero. L'endpoint standard resta utile anche senza estensioni numeriche.

Le operazioni ancora da specificare comprendono: scoperta delle capacità, ammissione della richiesta, consumo dello stream, append del risultato del tool, cancellazione e osservazione della chiusura. Le eventuali operazioni su checkpoint usano handle opachi e ambiti espliciti; non condividono oggetti C o memoria GPU con TypeScript.

L'ammissione preventiva riguarda input, schemi e contributi già noti. Non consente di conoscere esattamente le dimensioni del risultato di un tool non ancora eseguito: quel risultato richiede limiti, spill e una successiva verifica del contesto.

## Interfaccia C e trasporti

La struct delle operazioni comprende versione ABI, dimensione, ammissione, lettura e rilascio degli eventi, cancellazione e chiusura delle operazioni. Il contesto opaco appartiene all'adapter. Sessioni, checkpoint, restore e diagnostica hanno operazioni tipizzate e capacità esplicite; una funzione presente non prova che ogni modello supporti l'operazione.

Tutti gli adapter mantengono una semantica asincrona: l'ammissione non equivale alla conclusione. L'adapter diretto usa il proprietario del device e le code già presenti nel core; il thread dell'agente non esegue il forward. Gli adapter remoti normalizzano messaggi, errori ed eventi nello stesso contratto C. Puntatori, layout delle struct e prestiti di memoria restano locali; la rete trasporta schemi versionati e identificativi opachi.

HTTP resta utile per i provider interoperabili; gRPC è un candidato per generazione, controllo delle sessioni e stato del server LIE. Il limite delle API generiche riguarda le operazioni esposte, non la possibilità di trasportarle via HTTP: [gRPC usa HTTP/2](https://github.com/grpc/grpc/blob/master/doc/PROTOCOL-HTTP2.md). Se generazione HTTP e controllo gRPC convivono, devono condividere identità del server, epoca di avvio, sessione e operazione. Nessun retry automatico cambia protocollo per una richiesta il cui esito è incerto.

Il runtime gRPC ufficiale espone una [API C di basso livello](https://github.com/grpc/grpc/blob/master/include/grpc/grpc.h) e include codice C++; la scelta della dipendenza resta da qualificare rispetto al confine C17 del progetto. La chiusura di un RPC non certifica il retirement del lavoro numerico: il protocollo LIE deve esporre questa osservazione quando supportata.

## Scoperta mDNS di agenti e server

LIE dispone già del branch locale `feature/mdns-publisher`, esaminato a `b748950f32d79792c28eb912b9a186691d4a73f4`. Al controllo del 23 ottobre non ha un worktree attivo: i suoi quattro commit sono assenti da `develop@98c3a6f409f7f4a01d1b70cd8df07802fb20f181`, anche nel confronto per equivalenza delle patch. Il checkout di questo studio è invece basato su `b8af328a0ab3d3d125f5b07b40719fb6fb26bbfb`. La base da integrare è il publisher esistente; il browser dell'agente resta da implementare.

Nel branch, `src/mdns_publisher.c`, `src/server.c` e `docs/MDNS-DISCOVERY.md` definiscono già il seguente comportamento:

- `--advertise-api` abilita la pubblicazione e richiede `--host ::`; il listener API accetta IPv6 e IPv4 tramite dual stack. La pubblicazione avviene dopo l'apertura dei listener; il management resta separato e non viene annunciato.
- L'istanza predefinita è `LIE-API-<hostname sanificato>`, sostituibile con `--service-instance`. Le collisioni mantengono il nome e rendono osservabile il retry; lo shutdown ritira la pubblicazione.
- SRV indica la porta API. I soli TXT sono `api=1` e `protocol=http`; non attestano identità o readiness. Il client verifica separatamente `GET /health/ready`, con `200/UP` oppure `503/OUT_OF_SERVICE`.
- Il server pubblica soltanto: non chiama `synapse_mdns_browse()` e non mantiene una directory dei peer o degli agenti collegati.

Il branch usa `libsynapse-mdns`, libreria Synapse C17 indipendente su Avahi, con API/ABI major 1. Il checkout della libreria esaminato è `40b26675136eaea382c990edda7616b7bea33a63`, candidato `0.1.0-alpha.1`, senza modifiche locali. L'annuncio è opt-in a runtime, ma il branch rende l'SDK una dipendenza obbligatoria della configurazione completa e collega il server alla libreria condivisa. Il consumer usa il contratto pubblico `<synapse/mdns.h>` e verifica la versione. La disponibilità della libreria e del servizio Avahi ha uno stato distinto da una ricerca riuscita senza risultati.

Il registro `docs/PROGRESS.md` del branch riporta test di lifecycle, controlli ASan/UBSan sull'implementazione iniziale e prove Avahi sui due target. Distingue il successivo test di recovery, non rieseguito sotto sanitizer, e conserva un timeout di raggiungibilità DGX→Strix e un'anomalia di cache Avahi. Sono risultati storici del branch, non nuove prove sul `develop` attuale. L'integrazione deve adattarsi alle modifiche intervenute e ripetere le verifiche pertinenti.

I ruoli DNS-SD mantengono il contratto esistente; il nome del servizio agente è ancora una proposta. Il dominio `local.` è separato dal tipo:

| Tipo | Stato e servizio annunciato |
| --- | --- |
| `_synapse-lie._tcp` | Esistente nel branch: endpoint HTTP dell'API LIE, TXT `api=1` e `protocol=http`. |
| `_lie-agent._tcp` | Proposto: endpoint di controllo dell'agente, quando effettivamente in ascolto. |

Eventuali annunci per gRPC o metadati aggiuntivi richiedono un'estensione esplicita del contratto; non sono già supportati dal publisher. Endpoint con porte o protocolli distinti possono avere annunci separati, collegabili allo stesso nodo dopo verifica. Catalogo dei modelli, capacità effettive, carico e relazioni fra agenti e server si leggono dall'API applicativa; credenziali e contenuti delle sessioni non entrano negli annunci.

La directory dei peer appartiene al core C dell'agente. Copia i campi necessari durante le callback, limita record e byte, conserva famiglia IP e indice d'interfaccia, distingue più istanze sullo stesso host e verifica identità e capacità sul canale applicativo. Un nome o un identificativo nel TXT non autentica il peer. Un agente con sole connessioni uscenti può essere registrato dal server attraverso il protocollo applicativo; annunciare una porta inesistente non lo rende raggiungibile.

Lo stato di scoperta (`seen`/`stale`) è indipendente dallo stato della connessione e dalla disponibilità applicativa. Una scansione parziale o un annuncio non più osservato non chiudono una connessione funzionante. Per sapere quali agenti sono collegati a un server occorrono registrazione e stato della relazione applicativa, con una politica esplicita di scadenza. mDNS scopre servizi sul collegamento locale; endpoint configurati e altri meccanismi sono necessari oltre quel perimetro. [DNS-SD](https://www.rfc-editor.org/rfc/rfc6763), [mDNS](https://www.rfc-editor.org/rfc/rfc6762).

L'API attuale fornisce `synapse_mdns_browse()` con finestra di polling finita e publisher iterabile. Il browse è sincrono, la creazione del client precede la finestra e le osservazioni sono valide solo nella callback. Non espone un watch continuo, eventi di rimozione o TTL nel record pubblico. Il primo consumer può usare passaggi limitati fuori dal loop dell'inferenza, dichiarando risultati parziali e dati non aggiornati; un watch reattivo richiede un'estensione versionata della libreria indipendente. La pubblicazione segue l'apertura e chiusura degli endpoint posseduti e non avvia un nuovo demone Avahi.

## SSE e contratto reattivo

SSE è una proiezione HTTP degli eventi server verso il client. I comandi percorrono richieste HTTP o RPC; nel percorso diretto restano chiamate alla struct C. gRPC può esporre lo stesso modello semantico con streaming tipizzato. La scelta del trasporto non cambia chi possiede stato, crediti e completamento delle operazioni.

```mermaid
flowchart LR
    M[Osservazioni mDNS] --> D[Directory dei peer e verifica applicativa]
    D --> E[Eventi C posseduti e proiezioni limitate]
    J[Sessioni job e tool] --> E
    E --> N[Consumer diretto]
    E --> G[Stream gRPC]
    E --> S[Stream SSE per interfacce e osservatori]
```

La base HTTP già presente in LIE include `text/event-stream`, una scrittura pendente limitata per connessione e rilascio del prestito dell'evento nel callback di completamento. [`connection_transport.c`](../../src/http/connection_transport.c) e [`event_delivery.c`](../../src/http/event_delivery.c) collegano la consegna a [`events.h`](../../include/lie/events.h). Il [contratto HTTP reattivo](../reference/OPENAI-REACTIVE.md) distingue anche gli osservatori delle risposte conservate dal consumer del job. Questo non costituisce ancora un flusso generale degli eventi di lie-agent.

Il contratto proposto distingue:

- **Consumer dell'output del job:** un solo proprietario dei prestiti e dei crediti. La capacità di accettare output governa la domanda di inferenza; la fine di una scrittura di rete non certifica l'elaborazione da parte dell'applicazione remota.
- **Osservatori di sessioni e stato:** ricevono copie o proiezioni da un journal limitato; non possiedono crediti numerici e la loro disconnessione non cancella il lavoro dell'agente. La registrazione durevole degli effetti rimane distinta dal buffer di replay della rete.
- **Politica per client lenti:** stato e metriche possono essere aggregati; testo e risultati richiedono replay o recupero esplicito. Un client oltre la finestra riceve un'indicazione di risincronizzazione o viene disconnesso con un percorso di recupero, senza perdita silenziosa o crescita illimitata delle code.

Famiglie di eventi candidate sono `peer.observed`, `peer.stale`, `connection.changed`, `run.started`, `tool.started`, `tool.finished`, `output.delta`, `run.finished` e `resources.retired`. Lo stato osservato via mDNS non produce da solo un evento di connessione riuscita. Gli eventi espongono versione, ambito, origine, epoca, sequenza e identificativi di sessione/operazione; si garantisce ordine nel flusso definito, senza inventare un ordine globale tra macchine.

Per SSE, `id` e `Last-Event-ID` permettono di richiedere il replay delle osservazioni conservate. Non rieseguono comandi o tool e non equivalgono a una consegna exactly-once. Uno snapshot con cursore deve raccordarsi al flusso senza una finestra di eventi persi; epoca cambiata o cursore scaduto richiedono risincronizzazione esplicita. I commenti heartbeat tengono attivo il canale, senza attestare avanzamento del job. Il formato e la riconnessione sono descritti nello [standard SSE](https://html.spec.whatwg.org/multipage/server-sent-events.html).

Il controllo di flusso del trasporto non sostituisce quote, cancellazione e retirement del core. Anche [gRPC distingue scrittura e invio effettivo](https://grpc.io/docs/guides/flow-control/). Il lavoro da misurare riguarda memoria delle code, latenza di consegna, recupero e reattività; SSE da solo non stabilisce un aumento della velocità del modello.

## Funzionalità da qualificare

| Priorità | Funzionalità | Lavoro ancora necessario |
| --- | --- | --- |
| P0 | Due adapter sullo stesso ciclo | Definire il contratto alto livello e la normalizzazione degli eventi, senza duplicare il loop. |
| P0 | Scoperta e connessioni distinte | Integrare il publisher esistente; aggiungere consumer dell'API mDNS 1, directory limitata e verifica applicativa dei peer. Una scansione incompleta non stabilisce la presenza. |
| P0 | Eventi osservabili su trasporti diversi | Un consumer autorevole del job, proiezioni limitate, replay e risincronizzazione per gli osservatori SSE/gRPC. |
| P0 | Journal coerente con checkpoint numerici | Pubblicare un legame con una frontiera durevole; ricostruire dal journal quando il payload manca o è incompatibile. |
| P0 | Cancellazione con rilascio osservabile | Distinguere richiesta di stop, fine della consegna, esito degli effetti e retirement delle risorse. |
| P0 | Ripresa senza duplicare gli effetti | Identità durevoli delle operazioni; un esito incerto richiede verifica o idempotenza prima di un retry. |
| P1 | Rami con riuso del prefisso numerico | Collegare la ramificazione logica a checkpoint immutabili e quote; non richiede necessariamente più copie residenti sulla GPU. |
| P1 | Motivo verificabile del mancato riuso | Collegare rendering, identità e scelta effettiva della cache, mostrando solo cause accertate. |
| P1 | Politica agentica informata dal motore | Usare dati di ammissione e pressione delle risorse, conservando fairness e proprietà nel core C. |
| P1 | Ammissione dei contributi dei plugin | Verificare contesto e capacità prima di accettare un passo; distinguere conteggio esatto e stima. |

Sono priorità proposte per la fattibilità, non funzionalità implementate o dichiarazioni di originalità universale. L'obiettivo iniziale riguarda la combinazione coerente di questi contratti e l'accesso al motore.

## Verifica della fattibilità

1. Con fixture deterministiche, eseguire lo stesso dialogo con una tool call attraverso entrambi gli adapter e confrontare eventi, correlazioni ed esiti terminali. Gli input restano identici; non si richiedono risposte identiche tra modelli diversi.
2. Verificare interruzione durante coda, prefill, decode, esecuzione del tool e rimozione del plugin. Il vecchio ticket non deve poter annullare un lavoro successivo.
3. Simulare perdita del runner o del collegamento dopo un effetto e prima del risultato: conservarne l'incertezza senza ripeterlo automaticamente. Il checkpoint della KV non annulla gli effetti su file o rete.
4. Riavviare dal journal con checkpoint valido, mancante e incompatibile. Verificare che la ricostruzione sia dichiarata e che lo stato di prefisso non venga presentato come ripresa esatta del sampler.
5. Qualificare poi ogni combinazione reale di provider, modello e capacità, sotto il protocollo di coordinamento. Separare overhead dell'agente, trasporto, prefill, decode, capture/restore e costo dei plugin.
6. Con osservazioni mDNS simulate, verificare duplicati IPv4/IPv6, più istanze sullo stesso host, interfacce, TXT malformati, risultati parziali, libreria/Avahi indisponibili e dati non aggiornati. Nessun test ordinario pubblica servizi sulla LAN. Una connessione sana sopravvive alla perdita della sola osservazione mDNS.
7. Con consumer lenti e disconnessioni, verificare limiti delle code, isolamento dei crediti del job, raccordo snapshot/cursore, replay senza tool, scadenza del cursore e cambio d'epoca. Coprire cancellazione durante una scrittura e distinguere fine dello stream dal retirement.

Questo aggiornamento è uno studio di contratti. Non avvia server, modelli, build GPU o nuovi processi di plugin.
