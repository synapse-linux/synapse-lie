<!-- SPDX-License-Identifier: MIT -->
# Piano di sviluppo e prima distribuzione di lie-agent

Scelta confermata il 26 ottobre: `REMOTE` e `NATIVE` sono composizioni separate,
selezionate da `LIE_AGENT_BACKEND` in CMake. La tabella C con puntatori a funzione
rimane comune; non esiste un selettore del backend a esecuzione. Endpoint e
modello restano parametri della rispettiva build. Le due varianti hanno completato la nuova accettazione controllata sulla .161;
gli artefatti precedenti restano storici.

## Stato corrente — 26 ottobre 2026

La prima alpha è integrata in `develop` con `05f380c9f`; la separazione delle
composizioni è integrata localmente con `db973d0ad`. Il candidato successivo
`20c48f921` corregge le fixture dei due prodotti e chiarisce il significato dei
metadati delle patch. Prompt dei compiti, limiti e provider numerico restano invariati. Il proprietario
ha approvato il criterio «Valuta correttezza finale e costo»: otto risultati
finali corretti, compilazione e test riusciti; nove patch, 33 richieste e
87.967 token osservati. Sette casi soddisfano anche il precedente vincolo della
patch unica. Il suo fallimento HTTP rimane conservato, senza nuove esecuzioni
del modello. L'audit del 25 ottobre conserva il candidato precedente.

| Fasi | Stato verificato |
| --- | --- |
| LA01–LA10 | Implementate nel perimetro della prima alpha. |
| LA11 | Nuove varianti qualificate sulla .161: otto compiti con risultato finale corretto, costo osservato e due pilot tmux con modello reale. |
| LA12 | Completata nel perimetro privato: sei archivi, consumer, installazione autorizzata e postflight PTY/SSH con selettore nella stessa cartella. Pubblicazione sorgenti/tag/pacchetti separata e non eseguita. |
| LA13 | Avviata in `feature/agent-remote-control`: prova C17 unary HTTP/2/Protobuf con 31 casi normali e ASan/UBSan; esclusa dai pacchetti alpha. |
| LA14–LA16 | Sviluppi successivi, esclusi dalla prima alpha. |

Il nuovo [audit delle varianti](validation/agent-variants-target-2026-10-26.json)
identifica binari, sei archivi, risultati e costi correnti. L'[audit di integrazione
precedente](validation/agent-alpha1-integration-audit-2026-10-25.json) conserva
G01–G09 e gli artefatti storici. I compiti sono due fixture C17, tool
singoli/CodeMode, diretto/HTTP: non una valutazione generale della qualità di
coding o della velocità.

La [matrice di supporto](../guides/LIE-AGENT-ALPHA1.md) definisce la combinazione
Linux x86_64/gfx1150/immagine/modello qualificata. L'host Pop!_OS senza ICU77
non carica l'archivio nativo completo. Il terminale e la connessione SSH
posseduti sono qualificati; VT fisica e ultimo logout SSH globale restano
esclusi. Tokenizzazione preventiva esatta e qualità della compattazione con
modelli reali non sono qualificate.

La [cronologia](agent/HISTORY.md) raccoglie snapshot precedenti e fallimenti;
il relativo stato non sostituisce questa sezione. Le evidenze originali non
vengono riscritte. Pubblicazione dei pacchetti e installazione operativa sono
transizioni distinte dall'integrazione del sorgente.

## Ripresa operativa del 26 ottobre

La separazione dei backend è integrata nel develop locale con `db973d0ad`.
La composizione iniziale di riqualifica parte da questo commit; non si trasferiscono
automaticamente le prove del precedente candidato a questi binari.

1. Completato: due varianti e tre componenti per variante nell'immagine fissata,
   conservando il provider numerico e le dipendenze esterne.
2. Completato: copertura CPU distinta sul target di 73 casi REMOTE e 89 NATIVE,
   baseline completa Clang ASan/UBSan di 89 casi e verifiche mirate sul delta finale.
   Sono conservati anche i fallimenti delle fixture e dei tentativi precedenti.
3. Completato: otto compiti C17 con pesi originali e due pilot tmux con distacco,
   prosecuzione e riaggancio allo stesso processo. Le finestre GPU sono chiuse,
   le lease libere e `llama-router.service` ripristinato.
4. Completato nel perimetro privato: sei archivi riprodotti e consumati,
   installazione esplicitamente autorizzata, postflight delle varianti e
   chiusura/riaggancio PTY e SSH tramite selettore nella stessa cartella.
   La correzione del launcher termina soltanto il proprio client Docker;
   proprietario tmux e servizio rimangono attivi. Nessun tag o pacchetto
   pubblico è stato pubblicato.
5. Ripreso LA13: prototipo C17 unary HTTP/2/Protobuf, escluso dall'alpha, con
   identità/epoca verificate e 31 casi normali e Clang ASan/UBSan. Restano TLS,
   autenticazione, vita nel reactor, operazioni/sessioni, cancellazione e
   retirement prima dell'integrazione nel prodotto. LA14 dipende anche dallo SDK
   mDNS indipendente.

La prima finestra del nuovo candidato conserva un timeout dopo patch e test
riusciti: il modello ricontava i byte della patch. Il contratto del tool ora
chiarisce che dimensione UTF-8 e SHA256 restituiti sono misure del core C.
Sul candidato finale non si è aumentato il limite di 180 secondi per compito.
La seconda finestra conserva la correzione HTTP in due patch; la terza completa
NATIVE e i pilot senza ripetere il compito HTTP. Il nuovo criterio approvato
valida i risultati salvati e registra il costo; non riscrive i report originali.

## Risultato atteso della prima versione

Un utente avvia lie-agent in un repository e vede le sessioni del progetto, con stato del lavoro e terminali collegati. Può ricollegarsi oppure creare una sessione con la variante compilata: REMOTE usa un server configurato o scoperto sulla LAN; NATIVE usa il motore LIE incorporato. L'agente legge le istruzioni del progetto, cerca i sorgenti pertinenti, modifica una funzione, esegue i test consentiti e presenta diff ed esiti. Può richiamare un plugin TypeScript o un server MCP attraverso lo stesso registro dei tool. La chiusura della shell lascia proseguire il processo nella sessione tmux; un crash durante un effetto lascia un'incertezza esplicita nel journal.

La CLI deve funzionare anche nella console TTY Linux senza desktop. Testo, diff, conferme ed errori restano utilizzabili senza immagini, mouse o colori. L'esecuzione non interattiva produce eventi JSONL e codici di uscita documentati; quando manca un'autorizzazione richiesta dalla policy, restituisce uno stato esplicito senza attendere input invisibile.

| Area | Inclusa in 0.1.0-alpha.1 | Confine iniziale |
| --- | --- | --- |
| Interfaccia | CLI interattiva, comando singolo, JSONL, identità della variante compilata, sessioni e configurazione | Un utente locale; Linux; nessun desktop necessario. |
| Inferenza | Due composizioni separate, REMOTE e NATIVE, sulla stessa tabella di operazioni C | HTTP iniziale tramite Chat Completions con streaming; capacità certificate per coppia provider e modello. |
| Tool | Lettura, elenco e ricerca file, applicazione di patch con precondizioni, comandi con output limitato, diff e stato Git | Comandi non interattivi; solo processi figli posseduti; pubblicazione Git separata dalle modifiche locali. |
| Contesto | Istruzioni del progetto, contributi dei plugin, budget e compattazione recuperabile | Originali conservati; il conteggio dei token distingue valore esatto e stima. |
| Sessioni | tmux, selettore per progetto, stato del lavoro e dei terminali, journal durevole, artefatti e cronologia | Il distacco conserva il processo; dopo la sua terminazione si recupera il dialogo, senza garantire continuità esatta di KV, sampler o script. |
| Plugin TypeScript | Runner separato, manifest, SDK, tool e hook tipizzati su richiesta e contesto | Plugin installati esplicitamente e fidati; compilazione TypeScript in fase di build. |
| Codemode | Composizione JavaScript dei tool tramite il componente autonomo di Pi, con quote e cancellazione | Attivazione esplicita; ogni chiamata annidata passa dal core C. |
| MCP client | Tools, resources e prompts; stdio e Streamable HTTP; profili di versione dichiarati | Server configurati; credenziali predisposte dall'utente; le estensioni opzionali non supportate sono dichiarate. |
| Scoperta LIE | Riutilizzo del publisher esistente e browser mDNS con scansioni finite | Selezione del server e verifica applicativa; endpoint manuali sempre disponibili. |
| Eventi | Eventi C, JSONL e osservazione SSE locale opzionale, con snapshot e cursore | Il listener dell'agente è disattivato per default; quando abilitato usa loopback e autenticazione locale. |
| Consapevolezza del motore | Capacità effettive, usage, pressione delle risorse e riuso del prefisso quando osservabili | Dati assenti indicati come indisponibili; nessuna equivalenza presunta fra diretto e remoto. |
| Distribuzione | Pacchetti, configurazione di esempio, diagnostica, manuale e percorso di aggiornamento verificato | Il pacchetto identifica esattamente backend, runtime e funzioni qualificate. |

Il primo pacchetto destinato all'uso deve completare tutto questo per almeno un profilo reale qualificato in ciascun modo d'inferenza. Una fixture CPU può sbloccare lo sviluppo del runtime; non qualifica la distribuzione del profilo nativo con modello.

## Sessioni di progetto con tmux

Il requisito del 24 ottobre 2026 entra nella prima alpha ed è implementato nel worktree di sviluppo. L'avvio interattivo `lie-agent` dalla stessa cartella mostra automaticamente il selettore delle sessioni, comprese quelle terminate con storia recuperabile. Se non esistono sessioni, propone la creazione. Il percorso abituale non richiede comandi tmux manuali: si torna nella cartella e si esegue `lie-agent`; il semplice cambio di directory non avvia il programma e non richiede hook della shell.

Per riconoscere il progetto si propone la radice canonica del worktree Git corrente; fuori da Git si usa la cartella canonica di avvio. Le sottocartelle dello stesso worktree condividono l'elenco, mentre worktree distinti hanno elenchi distinti anche quando usano lo stesso repository Git. Un'opzione esplicita `--workspace` permette una radice diversa. Un indice privato dell'utente associa questa radice a un UUID stabile; directory rinominate o spostate richiedono una riassociazione esplicita. La cartella di avvio della sessione è conservata separatamente.

Esempio del selettore implementato, con testo CLI in inglese:

```text
Workspace: "/work/project"
  #  ID        Name                 State              Terminal
  1  a1b2c301  parser-fix           running            detached
  2  d4e5f602  api-review           waiting_approval   detached
  3  a7b8c903  tests                idle               attached (1)
  4  d1e2f304  old-analysis         stopped            detached
Select a session number, [n] New session, or [q] Quit:
```

Gli stati dell'agente includono `starting`, `running`, `waiting_input`, `waiting_approval`, `waiting_context`, `waiting_storage`, `idle`, `stopping`, `retirement_blocked`, `stopped`, `failed` e `unknown`. Il terminale è separatamente `attached` o `detached`, con il numero di client. Un processo vivo in attesa è distinguibile da uno che sta eseguendo un run; un pane ancora visibile dopo la morte del processo non vale come sessione attiva. Lo stato deriva dal core tramite IPC locale posseduto, con deadline e identità dell'incarnazione del processo; un PID o un vecchio file di stato da soli non provano la liveness. L'output JSONL include l'ultimo aggiornamento disponibile e usa `unknown` quando la verifica non riesce.

Selezionare una sessione viva effettua l'attach al processo esistente, senza rilanciare prompt, tool o modello. Chiudere il terminale, perdere la connessione SSH o usare `Ctrl-b d` stacca il client; il lavoro già autorizzato continua. Una richiesta di input o di nuova autorizzazione mette il run in attesa e compare nell'elenco. `Ctrl-C` richiede la cancellazione del run corrente; la chiusura esplicita della sessione usa il percorso di stop del core e attende il retirement del lavoro posseduto. La ripresa di una sessione terminata avvia invece una nuova incarnazione dal journal.

I comandi proposti sono `lie-agent sessions`, `lie-agent new`, `lie-agent attach <id>`, `lie-agent resume <id>` e `lie-agent stop <id>`. `attach` si limita a collegarsi a una sessione viva; `resume` richiede una sessione terminata e acquisisce il lock prima di avviarla. Il selettore presenta l'azione pertinente. È previsto un solo client con input per sessione; gli ulteriori accessi sono in sola lettura salvo trasferimento esplicito del controllo. L'avvio da dentro tmux è rilevato: sul server gestito si cambia sessione; da un server personale si apre il client gestito in una finestra dedicata, con comportamento da qualificare in G07.

Il launcher C usa un server tmux separato per utente, con socket privato, configurazione del prodotto e identità proprie per sessione e pane. Invoca il binario con argomenti distinti e working directory esplicita, senza comporre comandi shell da nomi o percorsi del progetto. Le opzioni di distacco sono controllate dal prodotto (`exit-unattached off`, `destroy-unattached off`). Il modello server/client di tmux permette di ricollegarsi ai terminali conservati; la conservazione di un pane terminato è distinta dalla vita del suo processo. [Manuale tmux](https://man.openbsd.org/tmux.1).

tmux conserva la continuità del processo finché host e processi restano vivi. Dopo un riavvio della macchina o la perdita del processo si usa il journal per recuperare la conversazione e gli esiti; non si promette di riprendere la stessa esecuzione numerica. La qualifica copre la chiusura e riapertura della connessione SSH posseduta. Le altre attività restano attive su indicazione del proprietario; l’ultimo logout SSH globale non è qualificato. Nessuna modifica automatica ai servizi di login è prevista.

Più sessioni possono esistere nello stesso workspace, ma gli effetti dei tool gestiti sono serializzati con un lock condiviso tra i processi dell'agente e precondizioni sul contenuto. Un crash del proprietario rende visibili gli effetti incerti prima di ammettere altre scritture potenzialmente in conflitto. La presenza di più sessioni tmux non moltiplica le risorse disponibili del modello: l'ammissione rimane nel motore; il selettore non carica modelli e il distacco non provoca automaticamente scaricamento o cancellazione.

## Provenienza delle integrazioni

| Componente | Base verificata | Azione |
| --- | --- | --- |
| Studio | Worktree `feature/synapse-lie-agent-feasibility`, base `b8af328a0ab3d3d125f5b07b40719fb6fb26bbfb` | Conservare gli studi e riconciliarli con la base di integrazione prima di implementare. |
| LIE sviluppato | `develop@98c3a6f409f7f4a01d1b70cd8df07802fb20f181` al controllo del 24 ottobre | Usare core, eventi, ammissione e validazione dei tool condivisi. Lo studio è precedente a questo commit. |
| Publisher mDNS | `feature/mdns-publisher@b748950f32d79792c28eb912b9a186691d4a73f4`, riferimento storico del publisher poi adattato | Publisher/listener adattati e integrati; fixture e pilot LAN fisico qualificati in G06. |
| Libreria mDNS | `libsynapse-mdns@40b26675136eaea382c990edda7616b7bea33a63`, API 1 | Consumare l'SDK indipendente; il browse attuale è sincrono e finito. |
| API di inferenza | Core C e Chat Completions con eventi semantici e tool validati | Costruire adapter del ciclo agentico, mantenendo proprietà numerica e scheduling nel motore. |
| Eventi HTTP | Scritture limitate e prestiti; osservatori delle Responses conservate | Riutilizzare i meccanismi applicabili; il journal RAM delle Responses non è il journal durevole dell'agente. |
| Codemode | Pacchetto autonomo `@earendil-works/pi-codemode` | Riutilizzare il componente, senza incorporare il ciclo dell'agente Pi. Pi codemode1.4.0 e QuickJS-WASI3.6.2 sono fissati con lockfile e notice; Node22.23.0 è esterno. |

I [contratti di inferenza e connessione](SYNAPSE-LIE-AGENT-INFERENCE.md) restano la base tecnica. Gli studi privati restano fuori dalla documentazione di prodotto; il relativo codice esterno non è parte dell’agente.

## Architettura e proprietà

```mermaid
flowchart TD
    CLI[Launcher C e selettore di progetto] --> TM[Sessione tmux e terminale persistente]
    TM <--> A[Core agente C17]
    F[CLI non interattiva e JSONL] <--> A
    A --> J[Journal della sessione e artefatti]
    A <--> I[Operazioni di inferenza C]
    I <--> N[Core LIE nello stesso processo]
    I <--> H[Server via HTTP]
    A <--> T[Registro tool e policy C]
    T <--> B[Tool nativi C]
    T <--> P[Runner plugin TypeScript]
    T <--> M[Client MCP C]
    C[Codemode isolato] <--> T
    D[Browser mDNS] --> A
    A --> E[Proiezioni limitate SSE]
```

tmux possiede il terminale persistente e ospita il processo dell'agente. Il core dell'agente possiede identità e stato logico della sessione, turni, policy, journal, contabilità e dispatch dei tool. Il core LIE possiede modello, stato numerico e scheduling del device. L'agent loop non chiama il forward sul proprio thread e non introduce un secondo scheduler del modello.

Il renderer del terminale, il runner TypeScript e gli osservatori ricevono proiezioni dello stato. Le rispettive disconnessioni hanno politiche esplicite; l'osservatore SSE non possiede il job. Il runner può contribuire logica attraverso l'SDK, mentre registrazioni, permessi e ammissione delle operazioni restano nel core.

Il runtime C è in `src/agent/`, i contratti in `include/lie/agent/` e le fixture in `tests/agent/`. `packages/lie-agent-sdk/` e `packages/lie-agent-runner/` restano i percorsi proposti per i componenti TypeScript da introdurre nelle rispettive fasi.

## Contratti da stabilizzare prima delle estensioni

### Inferenza e compatibilità dei modelli

La tabella C espone versione, dimensione, contesto opaco, capacità, ammissione, consumo e rilascio degli eventi, cancellazione e chiusura. Ogni adapter descrive quali osservazioni può fornire, incluso il retirement: una risposta HTTP terminata non implica conferma del rilascio numerico sul server.

La prima implementazione HTTP normalizza Chat Completions, SSE, correlazione delle tool call, reasoning disponibile, usage e completamento. I frammenti di argomenti restano provvisori fino a un turno terminale valido. La variante diretta usa lo stesso comportamento dell'agente e le API C condivise. Il protocollo della struct non diventa una serializzazione di puntatori o layout di memoria.

Ogni profilo conserva i vincoli del proprio modello: template, rappresentazione dei tool, reasoning da reinviare quando richiesto e ordinamento dei messaggi. La presenza di un endpoint compatibile non certifica tutti i profili. Le estensioni specifiche di un provider sono capacità versionate; le integrazioni avanzate con Files API e aggiornamenti del prompt durante la conversazione richiedono qualifiche dedicate.

### Tool e autorizzazioni

Il registro usa identità comprensive dell'origine del tool, schema, versione della registrazione e classe di effetti. La policy del core si applica a chiamate dirette, plugin, MCP e chiamate annidate di codemode. Un cambio del catalogo non sostituisce una funzione durante una chiamata in corso: la chiamata mantiene la registrazione ammessa.

Le autorizzazioni hanno ambito esplicito, coerente con le istruzioni e le scelte già espresse dall'utente. I contributi ricevuti da file, tool o server non possono cambiare autonomamente questa policy. Il modo di pianificazione limita gli effetti secondo una regola applicata dal core. In modalità non interattiva, una decisione mancante produce `needs_approval` nel protocollo macchina.

Le patch verificano la versione del contenuto letto, così una modifica concorrente non viene sovrascritta in silenzio. Processi e gruppi di processi avviati dall'agente hanno handle e generazioni posseduti; la cancellazione non prende di mira processi estranei. Gli output riportano codice di uscita, troncamento, artefatti e incertezza dell'esito.

Il validator degli argomenti deve avere un dialetto JSON Schema e limiti documentati. La conversione verso lo schema del modello rifiuta i vincoli che non può preservare. Il rendering di dichiarazioni TypeScript non sostituisce la validazione nel core.

### Journal e recupero

La proposta usa un journal strutturato transazionale SQLite, e artefatti esterni referenziati per contenuto. Ogni sessione ha il proprio database e un solo writer, protetto da lock contro avvii o resume concorrenti. Un piccolo indice di progetto aggiorna transazionalmente le associazioni fra workspace, sessione e istanza tmux; si riconcilia con journal e processi dopo un'interruzione. I dati risiedono nello storage privato dell'utente, fuori dai file versionati del progetto. Il journal mantiene la fonte durevole della storia, distinta dallo scrollback del terminale. Persistenza e migrazioni non bloccano il loop numerico; formato, durabilità e coordinamento tra sessioni si chiudono in LA02.

Le registrazioni distinguono intenzione, autorizzazione, dispatch, esito osservato, risultato durevole e consumo nel dialogo. L'intenzione di un effetto deve essere durevole prima del dispatch. Un crash fra dispatch e risultato può lasciare `outcome_unknown`: il recupero verifica l'effetto o richiede una scelta, senza eseguirlo nuovamente per semplice assenza del risultato.

La ripresa ricostruisce la conversazione dal journal e rende visibili compattazioni, artefatti mancanti e incompatibilità. I sommari conservano riferimenti agli originali e una versione della proiezione. Un checkpoint numerico futuro può accelerare questa ricostruzione, ma non sostituisce il journal degli effetti. Il writer deve fermare nuove operazioni con effetti quando non può più garantire la registrazione richiesta.

### Plugin TypeScript e codemode

Il primo SDK comprende manifest e versione API, dipendenze risolte in build, registrazione di tool, contributi al prompt e al contesto, hook prima e dopo richiesta o tool, eventi di sessione e cleanup. Ordine, deadline, gestione degli errori e ambito di ogni hook sono definiti. Il core valida i risultati degli hook e riapplica la policy dopo una trasformazione degli argomenti.

Il runner Node separato carica JavaScript compilato da TypeScript; la versione del runtime è fissata nel pacchetto. I plugin iniziali sono fidati: separare i processi gestisce i guasti, ma non confina da solo gli accessi diretti del plugin al sistema. Le operazioni offerte dall'SDK attraversano sempre il core. Il caricamento di plugin ostili richiede una fase distinta di confinamento.

Il componente Pi esegue JavaScript del modello in QuickJS/WASM e può essere usato autonomamente. La composizione LIE fissa codemode `1.4.0`, `quickjs-wasi` `3.6.2` e Node `22.23.0`, con inventari dei payload e licenze nel componente opzionale. Il contratto upstream distingue il risultato di cancellazione dall'uscita effettiva del worker. [Componente](https://github.com/earendil-works/pi/tree/main/packages/codemode), [manifest](https://github.com/earendil-works/pi/blob/main/packages/codemode/package.json).

L'integrazione proposta espone al modello un tool JSON `{code}`; ogni operazione annidata rientra nel registro C, con correlazione al parent e journal proprio. Quote di memoria, tempo, chiamate e output sono imposte dall'host. Lo slot rimane occupato fino alla chiusura effettiva del worker; un runner dedicato permette di confinare anche il guasto di codemode. Il primo rilascio riprende la conversazione dopo un crash, non riesegue automaticamente lo script. La ripresa deterministica offerta dal componente è una candidata successiva, da collegare ai risultati durevoli delle chiamate. [Lifecycle e ripresa upstream](https://github.com/earendil-works/pi/blob/main/packages/codemode/README.md).

### MCP client

L'agente è host MCP con client posseduti dal core C. La prima distribuzione comprende `tools/list` e `tools/call`, catalogo e lettura delle risorse, elenco e recupero dei prompt, paginazione, errori, progressi e aggiornamento del catalogo. Le risorse diventano contributi espliciti al contesto; i prompt restano template selezionabili e non acquistano autorità sulle istruzioni dell'utente.

I trasporti sono stdio con framing delimitato da newline e Streamable HTTP con risposte JSON o SSE. I profili da qualificare sono `2025-11-25` e `2026-07-28`: il primo usa `initialize`, il secondo metadati per richiesta e discovery delle capacità. La selezione avviene tramite operazioni senza effetti prima di invocare tool; un errore dopo il dispatch non abilita un retry su un altro profilo. [Trasporti](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports), [versioni](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning), [lifecycle 2025](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle).

I profili hanno decoder e lifecycle distinti. In particolare, la revisione HTTP 2026 usa stream legati alle richieste e non prevede la ripresa con `Last-Event-ID`; il replay SSE dell'agente non può essere trasferito automaticamente al trasporto MCP. Chiudere uno stream segnala abbandono secondo quel profilo, senza annullare effetti già prodotti dal server. [Streamable HTTP 2026](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http).

Il profilo iniziale supporta server locali configurati e server HTTPS con credenziali predisposte; OAuth interattivo, MCP Apps, sampling, elicitation e Tasks restano estensioni successive e non vengono pubblicizzate come disponibili. Il client gestisce richieste non supportate secondo il profilo. Il vecchio trasporto HTTP+SSE del 2024 non è nel primo perimetro. Le credenziali restano fuori da prompt, journal degli argomenti e annunci mDNS.

Nel trasporto stdio, stdout del server è riservato ai messaggi del protocollo; i log sono raccolti separatamente da stderr. Dimensione dei messaggi, paginazione e notifiche hanno limiti propri. La cancellazione è tradotta secondo la revisione negoziata, conservando nel journal l'eventuale incertezza sugli effetti remoti.

I processi MCP locali appartengono all'agente soltanto quando li ha avviati. La perdita del collegamento rimuove o rende indisponibili le registrazioni senza ripetere tool di esito incerto. La discovery mDNS dei server LIE non avvia eseguibili MCP né abilita automaticamente i relativi tool.

### Discovery e flussi reattivi

Il publisher esistente annuncia `_synapse-lie._tcp`, porta API e TXT `api=1` e `protocol=http`. La prima integrazione aggiunge scansioni finite fuori dal loop dell'inferenza e una directory con limiti, interfaccia, famiglia IP e stato di aggiornamento. Dopo la selezione, il client verifica raggiungibilità, identità configurata, readiness e capacità applicative. `seen`, connessione attiva e motore pronto rimangono stati distinti.

La scoperta continua di comparsa e rimozione richiede un'estensione della libreria mDNS indipendente. Il rilevamento degli agenti collegati richiede registrazione e liveness applicativi: mDNS può indicare endpoint di controllo, mentre una relazione agente-server deve essere confermata dal protocollo. Queste due funzioni entrano nella fase 0.2.

Gli eventi dell'agente includono origine, epoca, sequenza e identità di sessione, run e operazione. JSONL e SSE ricevono proiezioni limitate; un cursore scaduto richiede snapshot e risincronizzazione. Gli osservatori lenti non trattengono crediti del modello. Metriche e stato possono essere aggregati; i risultati dei tool hanno una rappresentazione durevole recuperabile. I [contratti di connessione](SYNAPSE-LIE-AGENT-INFERENCE.md) specificano la separazione fra fine dello stream e retirement.

## Quote iniziali proposte

Le quote sono configurabili e vengono pubblicate dalla diagnostica. I valori seguenti sono un punto di partenza da misurare in LA11, non risultati di consumo già ottenuti.

| Risorsa | Valore o regola iniziale | Esaurimento |
| --- | --- | --- |
| Turni | Un run attivo per sessione; una generazione alla volta nel profilo iniziale | Ammissione in coda limitata o rifiuto esplicito. |
| Tool | Fino a quattro letture indipendenti; effetti serializzati per workspace | Il core decide l'indipendenza; le annotazioni esterne non bastano. |
| Codemode | Un worker per sessione, 32 MiB di heap VM, 60 secondi e 64 chiamate per esecuzione | Stop richiesto; slot e contabilità conservati fino al retirement. |
| Messaggi | 4 MiB per messaggio strutturato | Rifiuto prima dell'allocazione non limitata; allegati tramite artefatti. |
| Replay osservatori | 8 MiB per sessione | Cursore scaduto e risincronizzazione; il journal degli effetti rimane distinto. |
| Disco | 1 GiB per workspace per journal e artefatti nel profilo iniziale | Avviso prima del limite; stop alle nuove ammissioni che richiedono spazio. |
| Contesto e output del modello | Limiti dichiarati dal profilo, con budget per run e riserva per tool e risposta | Compattazione esplicita o rifiuto; nessun troncamento silenzioso. |

Il limite della VM non è un limite all'RSS di Node o alle allocazioni native. Occorre misurare e limitare separatamente processo runner, code IPC, output e artefatti. La raccolta degli artefatti non elimina registrazioni attive o gli ultimi risultati necessari a risolvere esiti incerti. L'utente può rimuovere sessioni concluse con un'operazione esplicita; il prodotto non accumula indefinitamente evidenze di test.

## Fasi di implementazione

Gli identificativi LA restano stabili. Ogni fase termina con il deliverable e la verifica indicati; l'integrazione procede su `feature/*` dalla base `develop` scelta in LA01. La disponibilità dei target GPU e delle dipendenze determina il calendario della qualificazione, senza bloccare il lavoro sulle fixture del runtime.

| ID | Fase e deliverable | Dipendenze | Criterio di completamento |
| --- | --- | --- | --- |
| LA01 | Baseline, inventario dipendenze e contratto di rilascio: fissare commit LIE, profili modello, versione tmux supportata, runtime Node, codemode, SDK mDNS e licenze; preservare gli studi locali | Nessuna | Matrice di capacità iniziale e build CPU riproducibile; piano delle integrazioni di branch senza perdere modifiche locali. |
| LA02 | Contratti C dell'agente, eventi, identità workspace/sessione/processo, IPC di stato, indice e journal per sessione; validator e formato durevole | LA01 | Fixture di ammissione, ordine eventi, quote, chiusura, lock tra sessioni e recovery con scritture interrotte; due launcher non creano due proprietari della stessa sessione. |
| LA03 | Registro tool, policy e strumenti nativi; CLI minima, launcher tmux e protocolli di input/output | LA02 | Su repository temporaneo: lettura, patch con conflitto, comando riuscito/fallito, timeout e rifiuto autorizzativo; primo attach/detach conserva lo stesso processo. |
| LA04 | Adapter HTTP e primo ciclo completo modello → tool → modello | LA02, LA03 | Parsing SSE frammentato, tool provvisori rifiutati, fine turno valida, usage e cancellazione; primo scenario con endpoint reale quando disponibile. |
| LA05 | Adapter LIE diretto e capacità del motore | LA04 | Fixture dello stesso scenario tramite core C; nessun forward sul thread dell'agente; prestiti e retirement verificati. La prova con modello reale è obbligatoria in G02. |
| LA06 | Selettore delle sessioni per progetto, lifecycle tmux, stato verificato, contesto, compattazione, ripresa e artefatti | LA03, LA04, LA05 | Chiusura della shell e nuovo attach conservano il run; worktree separati, stati e attese corretti; crash a ogni frontiera di effetto senza ripetizione automatica; resume preserva storia e risultati. |
| LA07 | Runner TypeScript, SDK e un plugin di riferimento con tool e hook | LA02, LA03, LA06 | Build e typecheck; attivazione, dipendenze mancanti, rimozione con chiamate pendenti e perdita del runner senza corrompere il core. |
| LA08 | Client MCP C con stdio, HTTP, risorse, prompt e due profili di protocollo | LA02, LA03, LA06 | Matrice di interoperabilità per entrambi i trasporti e le revisioni; almeno un server reale compatibile per trasporto; credenziali e lifecycle verificati. |
| LA09 | Codemode tramite componente autonomo e tool del registro comune | LA07, LA08 | Uno script combina tool nativi, TypeScript e MCP; ogni effetto è registrato; quote, errore e cancellazione rispettano il retirement. |
| LA10 | Publisher/browser mDNS, directory dei server ed eventi osservabili SSE | LA04, LA06; branch publisher | Fixture di scansione e client lenti; selezione endpoint e verifiche applicative; LAN e ritiro dell'annuncio qualificati separatamente. |
| LA11 | CLI completa, diagnostica, pacchetti, prove di durata e qualificazione della prima alpha | LA05–LA10 | Tutti i gate del rilascio sotto superati; artefatti installabili e procedura di rollback verificata. |
| LA12 | Pilot e distribuzione 0.1.0-alpha.1 | LA11 | Scenario completo sul target scelto, matrice di supporto pubblicata e installazione controllata autorizzata. |
| LA13 | Controllo remoto avanzato LIE e gRPC | LA12 | Scelta della dipendenza compatibile con il confine C17; identità/epoca/sessione condivise e protocollo di retirement con prove di interruzione. |
| LA14 | Watch mDNS e registro degli agenti connessi | LA12; estensione SDK indipendente | Add/remove reali, scadenze applicative, più interfacce e separazione tra annuncio perso e connessione sana. |
| LA15 | Checkpoint collegati al journal, rami di sessione e possibile ripresa deterministica codemode | LA12, LA13 per il percorso remoto | Frontiera durevole comune, compatibilità esplicita e ricostruzione quando lo stato numerico manca; effetti esterni non rieseguiti. |
| LA16 | Estensioni dell'ecosistema e versioni successive | LA12; dipendenze specifiche per funzione | Qualifiche distinte per OAuth MCP, input richiesto dal server, LSP, browser, skill, renderer immagini, GUI e workflow. |

LA07 e LA08 possono essere sviluppate indipendentemente quando il registro e il journal sono stabili; LA10 può procedere mentre si completano le estensioni. Questo indica dipendenze tecniche, non assegna implicitamente lavoro ad altri agenti.

Le dipendenze di implementazione si chiudono con i contratti e le fixture pertinenti. Le prove su modelli reali e LAN sono gate obbligatori di LA11: possono essere anticipate quando il target è disponibile, senza arrestare lo sviluppo delle altre fixture durante l'attesa.

Il primo incremento completato, **LA01–LA04**, comprende CLI C con avvio dentro tmux e attach/detach, journal, un tool di lettura, una patch controllata, un comando e adapter HTTP. È una prova completa del ciclo su cui costruire il resto. Il rilascio 0.1.0-alpha.1 richiede anche il selettore completo, il modo diretto, le estensioni e i gate di LA11; il primo incremento non viene presentato come prodotto già completo.

## Gate della prima distribuzione

| Gate | Prova richiesta | Evidenza di uscita |
| --- | --- | --- |
| G01 Core e parser | CTest mirati, ASan/UBSan e input frammentati/malformati per JSON, SSE, IPC e MCP; lifetime di prestiti e cancellazioni | Comandi, exit code e report sul commit candidato; nessun errore sanitizer irrisolto nel perimetro. |
| G02 Inferenza reale | Un profilo LIE nativo e uno HTTP con modello reale; dialogo con tool e continuazione | Identità del modello e configurazione, trace degli eventi ed esiti. Per LIE sullo stesso modello si confronta il contratto, non si presume identità stocastica dei token. |
| G03 Effetti e recovery | Crash prima/dopo dispatch e commit del risultato, perdita del runner, rete interrotta, disco pieno, aggiornamento schema e scritture concorrenti tra sessioni | Nessun effetto ripetuto automaticamente; esiti incerti visibili anche alla sessione concorrente; un solo proprietario per journal; recovery o errore diagnosticabile. |
| G04 Estensioni | Plugin con hook, MCP sui due trasporti e revisioni, codemode con chiamate annidate | Le chiamate attraversano lo stesso controllo; versione, schema ed errori non compatibili sono espliciti. |
| G05 Reattività e risorse | Consumer lento, output eccessivo, coda piena, cancellazione e runner che tarda a terminare | Memoria e code rispettano i limiti; contatori tornano alla base dopo la chiusura; la latenza di stop è misurata per fase. |
| G06 Discovery | Fixture senza LAN, poi pilot fisico con istanze possedute e porte dedicate | Nessuna deduzione di readiness dal solo annuncio; ritiro verificato, timeout e record obsoleti conservati come risultati. |
| G07 TTY e persistenza tmux | PTY Linux con TERM=linux, chiusura del terminale/SSH di prova posseduto, attach da altro terminale, resize, più sessioni e worktree, tmux preesistente, input non interattivo e output rediretto | Il run continua con la stessa identità senza duplicare tool; attese di approvazione visibili; `attached` distinto da `running`; processo morto o stato obsoleto non mostrato come attivo; JSONL leggibile. |
| G08 Installazione e aggiornamento | Installazione isolata, configurazione pulita, tmux assente/incompatibile, runtime opzionale assente, perdita del server tmux, upgrade e rollback | Dipendenze identificate; assenza di tmux diagnosticata; dopo perdita dei processi il recupero usa il journal; backup prima di migrazioni irreversibili. |
| G09 Utilità e costo | Suite di compiti su repository fixture con patch attesa e test verificabili, sia con tool singoli sia con codemode | Tasso di successo, richieste al modello, token, tempo dei tool e overhead; qualità conservata prima di dichiarare un risparmio. |

I benchmark separano tempo del modello, overhead dell'agente, trasporto, plugin e tool. I miglioramenti PP/TG restano soggetti alla [qualificazione dell'inferenza](../INFERENCE-REACTIVE.md); il solo uso di C, eventi o codemode non li dimostra. I test GPU seguono il [protocollo di coordinamento](../COORDINATION.md). Le verifiche ordinarie usano porte loopback effimere e possiedono soltanto i loro processi figli.

I test tmux usano socket, configurazioni, directory e processi dedicati; il cleanup interessa solo le istanze create dal test. La continuità dopo il distacco si verifica inizialmente con un tool controllato e un journal, poi nello scenario reale qualificato. Le prove documentali non sostituiscono questo gate.

## Distribuzione e gestione operativa

Il pacchetto base comprende eseguibile C, configurazione, manuale e dipendenza tmux per le sessioni interattive persistenti. Se tmux manca o è incompatibile, l'avvio interattivo lo segnala; il modo esplicito non interattivo resta in foreground, con lifecycle documentato. Una variante di build abilita il collegamento diretto al core LIE; le dipendenze GPU appartengono a quella variante. Runner TypeScript, SDK e asset WASM sono componenti versionati separati, installabili insieme al profilo completo. Il runtime non scarica dipendenze durante un turno. Il supporto mDNS dichiara la dipendenza dall'SDK e da Avahi senza avviare o riconfigurare il demone del sistema.

Il primo target proposto è Linux x86_64; Linux aarch64 entra nella matrice solo dopo le stesse verifiche native. Il modo HTTP non richiede una GPU sull'host dell'agente. Il modo diretto resta limitato a backend e modelli effettivamente qualificati, senza forward CPU del modello. Il motore numerico conserva i confini C17/C++/HIP già stabiliti dal progetto.

Configurazione, credenziali, sessioni e log diagnostici hanno destinazioni distinte. La diagnostica riporta build, revisioni dei contratti, backend, capacità disponibili, dipendenze mancanti e limiti. L'output CLI rimane in inglese deterministico; dati e protocolli sono indipendenti dalla locale. Il manuale iniziale segue i comandi dell'alpha; la dichiarazione di CLI definitiva attiva il requisito di manuali per tutte le locale previste dal workspace.

Il rilascio produce inventario delle dipendenze, licenze e provenienza, checksum degli artefatti, configurazione di esempio, matrice dei modelli e procedura di recovery. L'aggiornamento conserva i dati e verifica il formato prima di modificarlo; il rollback del binario non viene confuso con il downgrade automatico di un database migrato. Build, merge, pubblicazione dei pacchetti e installazione sul target sono passaggi distinti; il pilot viene eseguito solo dopo che il candidato è concreto e verificabile.

## Funzioni successive e decisioni da chiudere

La versione **0.2** completa controllo LIE remoto, watch mDNS, registrazione degli agenti, compatibilità MCP aggiuntiva e checkpoint legati al journal. Per gRPC occorre qualificare la dipendenza rispetto al requisito C17: l'esistenza di un'API C non elimina l'implementazione C++ del runtime ufficiale. Le operazioni avanzate possono essere specificate prima del trasporto definitivo; la prima alpha non dipende da questa scelta.

Una versione successiva affronta rami di sessione con riuso numerico, scheduling agentico informato dal motore, workflow durevoli e coordinamento di più agenti. LSP, browser, skill, suggerimenti didattici, scaffolding dei plugin e interfacce grafiche restano estensioni con gate propri. Il supporto immagini in emulatori grafici e un eventuale viewer framebuffer/DRM per TTY appartengono ai frontend. La loro assenza non limita l'uso testuale dell'agente.

| Decisione | Raccomandazione | Fase che la chiude |
| --- | --- | --- |
| Versione e profili della prima distribuzione | 0.1.0-alpha.1, singolo utente Linux, diretto e HTTP | LA01 |
| Sessioni persistenti, requisito confermato | tmux nella prima alpha, selettore per worktree/cartella, journal per sessione; tmux3.2 e pilot TERM=linux qualificati | LA01–LA03, completamento LA06, gate G07 |
| Node e codemode | Runtime Node compatibile, pacchetto autonomo con revisione e lockfile fissati | LA01, conferma lifecycle in LA09 |
| Journal e validazione degli schemi | Writer C transazionale SQLite; validator con dialetto dichiarato | LA02 |
| Profili MCP | 2025-11-25 e 2026-07-28, stdio e Streamable HTTP, credenziali configurate | LA01 per il perimetro, LA08 per l'interoperabilità |
| Integrazione mDNS | Riutilizzare il branch publisher; browse finito nella alpha | LA10 |
| Quote e supporto delle piattaforme | Valori iniziali sopra; pubblicare solo combinazioni verificate | LA11 |
| gRPC e checkpoint remoti | Seconda fase con contratti e dipendenze qualificati | LA13, LA15 |

Il server MCP resta escluso dal piano corrente anche nelle fasi successive; un'eventuale futura necessità richiederà un nuovo requisito.


<details>
<summary>Collegamenti agli snapshot storici spostati</summary>

<a id="qualifica-precedente-della-prima-alpha"></a>
[Qualifica precedente della prima alpha](agent/HISTORY.md#qualifica-precedente-della-prima-alpha)

<a id="cronologia-di-attuazione--snapshot-precedenti-del-25-ottobre-2026"></a>
[Cronologia di attuazione — snapshot precedenti del 25 ottobre 2026](agent/HISTORY.md#cronologia-di-attuazione--snapshot-precedenti-del-25-ottobre-2026)

</details>
