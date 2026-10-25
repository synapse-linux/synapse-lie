<!-- SPDX-License-Identifier: MIT -->
# Piano di sviluppo e prima distribuzione di lie-agent

## Stato corrente — 25 ottobre, composizione alpha1 qualificata

La composizione preparata con develop è congelata in source8, albero
`f7236a64e53f2211b2ff40c9bf22a4534fbe2c51`. Passano tutti gli otto casi
rigorosi con modello reale, diretti e HTTP, tool singoli e CodeMode, più il
replay indipendente con otto compilazioni/test C locali. Gli archivi candidati
e quelli finali passano installazione/recovery; sei scenari PTY Linux passano
con gli agenti nativo e sanitizer. I tre pacchetti finali sono riprodotti
localmente byte per byte, mantenendo i binari qualificati.

La policy C opzionale del gateway conserva schemi/descrizioni annidati e
permessi; la guida richiede di osservare il contenuto prima di costruire patch.
Le qualifiche mirate dei tre incrementi coprono dieci, tre e due casi, con
sovrapposizioni, normalmente e con ASan/UBSan; il driver sintetico passa in
entrambe le modalità. I fallimenti r7/r8/r9 restano conservati, con oracoli e
limiti invariati. Il servizio è ripristinato, i lease liberi e i modelli invariati.

L'[audit di integrazione](validation/agent-alpha1-integration-audit-2026-10-25.json)
identifica gli artefatti e le prove riutilizzate per G01–G09. LA11 è completa
nel perimetro dichiarato; LA12 conserva il pilot privato. Il runtime completo
richiede l'immagine qualificata: l'host Pop!_OS non ha ICU77. Merge effettivo,
pubblicazione e installazione di sistema restano transizioni separate, soggette
alle autorizzazioni della policy. Le precedenti qualifiche source18/source20
qui sotto restano riferite ai rispettivi artefatti storici.

### Qualifica precedente della prima alpha

La revisione indipendente dell’archivio source18 conferma G02 e G09: otto
compiti original-weight, due fixture C17 × due strategie × diretto/HTTP,
con patch esatta, compilatore e test separati, risposta finale, metriche e
retirement. Codemode riduce richieste/token nei casi osservati ma aumenta il
tempo totale; non è dimostrato un guadagno generale. Il pilot reale in tmux
conserva PID/nonce durante chiusura e riapertura del terminale posseduto.
Il proprietario ha precisato «non c'è bisogno che chiudi le altre attivitò»:
G07 si riferisce quindi alla connessione posseduta, lasciando herdr/rsync attivi.
Non sono qualificati l’ultimo logout SSH globale né una console VT fisica.
La revisione e gli hash sono in
`evidence/agent-release-20261024/target-161-source18-independent-task-review.json`.

G01/G03/G04 mantengono le qualifiche CPU e upstream documentate; G05 è una
qualifica finita delle risorse; G06 include la LAN fisica e il ritiro. G07/G08
comprendono tmux3.2, sei PTY TERM=linux e consumer degli archivi completi.
Il supporto nativo completo riguarda l’immagine ABI registrata: ICU77 manca
sull’host Pop!_OS. LA01–LA10 sono implementate nel perimetro della alpha;
restano limiti dichiarati, senza estendere il supporto a tokenizzazione esatta,
qualità della compattazione reale o guasti fisici di alimentazione.
LA11 è completa nel perimetro della alpha: gli archivi finali versionati hanno
qualifica CPU, modello reale, consumer e riproduzione byte-identica locale.
LA12 ha superato il pilot isolato con modello reale; la pubblicazione è pendente.
L’[audit finale](validation/agent-alpha1-candidate-audit-2026-10-25.json)
registra la matrice finale di otto compiti sulla versione alpha1. Installazione di sistema, merge, tag e
pubblicazione restano passaggi distinti. Le sezioni storiche sotto descrivono
snapshot precedenti e non sostituiscono questo stato. LA13–LA16 restano successive.


La prima versione proposta è **0.1.0-alpha.1: un agente per lavorare sul codice da terminale, con core C17, sessioni persistenti tramite tmux, accesso diretto o HTTP all'inferenza, plugin TypeScript, MCP client e codemode**. Deve leggere un progetto, proporre e applicare modifiche autorizzate, eseguire verifiche e continuare a lavorare quando si chiude il terminale. Tornando nella stessa cartella, l'utente ritrova le sessioni e può ricollegarsi. Il valore iniziale è un unico controllo di tool, stato ed effetti, collegato alle capacità reali del motore LIE.

La decisione del 24 ottobre 2026 esclude **lie-agent come server MCP** dal perimetro attuale. Non è una dipendenza di nessuna fase. L'eventuale API HTTP dell'agente per osservare sessioni è un'interfaccia distinta.

Le scelte di linguaggio, i due modi d'inferenza, la struct C con puntatori a funzione e la gestione delle sessioni con tmux sono confermati. Il contenuto delle versioni, le altre dipendenze e i valori iniziali dei limiti sotto indicati sono la proposta di attuazione. Questo piano definisce lavoro e criteri di rilascio; lo stato verificato dell'implementazione è riportato sotto.

## Cronologia di attuazione — snapshot precedenti del 25 ottobre 2026

È presente il percorso **C17 via HTTP, sia in foreground sia con sessioni persistenti tmux**, versione di sviluppo `0.1.0-alpha.1-dev`: ABI dei backend, journal per sessione e indice SQLite, lock dei writer, latch del workspace, parser SSE, tool nativi, policy di scrittura/comandi, CLI JSONL e selettore per progetto. Il controllo locale verifica utente, lease e nonce del processo; attività e client collegati hanno stati distinti. La [guida di sviluppo](../guides/LIE-AGENT.md) fornisce comandi reali; i [contratti](../reference/AGENT.md) descrivono il comportamento implementato.

Le 74 fixture della composizione HTTP, con la qualifica SDK upstream configurata, passano sia nel build normale sia con Clang ASan/UBSan e leak detection. Comprendono storage, parser/loop HTTP, tool nativi, tmux, ambiente, tre prove di riconciliazione, tre di istruzioni/budget, tre di compattazione, tre di artefatti, tre di lifecycle e una di controllo input e una dell’allocatore quota e tre dello storage del prodotto descritte sotto. Il ciclo HTTP usa un endpoint sintetico posseduto: legge, sospende una patch non autorizzata, riprende dopo autorizzazione esplicita, applica la patch, esegue un comando e produce una risposta. La prova tmux usa l'eseguibile upstream 3.8 e PTY reali: il comando può completarsi soltanto dopo la chiusura del terminale; PID e nonce rimangono invariati. Include selettore, worktree distinti, observer e trasferimento del controllo, resume concorrenti, stato/nonce obsoleti, client IPC parziale e stop durante un comando. La fixture di ambiente verifica anche tmux personale con client annidato, resize, input rediretto, dipendenza assente/incompatibile e recupero del journal dopo perdita del server gestito. Non è una qualificazione con modello reale. Tentativi falliti e verifiche riuscite sono conservati in `evidence/agent-release-20261024/`.

La composizione opzionale `LIE_BUILD_AGENT` aggiunge l'adapter C diretto al core esistente e diciassette fixture native, per 91 test agente riusciti normalmente e con Clang ASan/UBSan. Il ciclo comune esegue `read_file`, registra il risultato e riusa lo stesso owner per un messaggio successivo. Sono verificati prestiti, testo/reasoning, tool validi e malformati, cancellazione prima dell'ammissione e durante una barriera del provider, ritiro effettivo del job e chiusura del modello trattenuta fino a retry esplicito. La CLI accetta `--backend native`, percorso assoluto del modello, contesto e chunk; i profili persistenti conservano queste opzioni. Il caricamento è lazy sul core owner esistente e il modello rimane residente tra i messaggi. Il lease nativo impedisce altri owner lie-agent concorrenti; le fixture hanno un namespace distinto da quello dei device reali. Lo shutdown trattiene processo, lease e IPC in `retirement_blocked`; ripetere `stop` con nonce valido autorizza un solo retry. Il modo foreground richiede un ulteriore SIGINT/SIGTERM. Le fixture usano lo stesso launcher e host, collegati a un esecutore di test: gli eventi dichiarano `native-fixture` e `native_inference=false`. Il prodotto senza provider rifiuta il modo diretto; nessun fallback sintetico. Restano da qualificare composizioni con provider GPU e modelli reali.

La riconciliazione degli effetti incerti è implementata in C: `effects` legge le operazioni senza acquisire il writer; `reconcile` applica un rapporto esplicito con identità complete, decisione e nota. L'operatore può riferire un esito osservato, dichiarare che l'operazione non è stata applicata oppure accettare esplicitamente un'incertezza che resta marcata. Risoluzione, messaggio correlato al tool, audit e rilascio del latch sono una transazione unica, senza ripetere l'esecuzione originale o avviare inferenza. IPC con nonce serve gli owner vivi e liberi; senza owner si acquisisce il writer. `agent-reconcile-store`, `agent-reconcile-cli` e `agent-reconcile-tmux` verificano tutte le decisioni, un comando completato prima del crash senza risultato durevole, prosecuzione senza duplicarlo, owner non verificato/occupato, nonce obsoleto, duplicati, latch incongruente, rollback dopo errore nell'audit e ambito delle autorizzazioni su un nuovo messaggio. I rapporti restano dichiarazioni dell'operatore, non una verifica autonoma dell'effetto esterno.

Sono implementati anche istruzioni di progetto e budget stimati: il core legge AGENTS.md ereditati e specifici per directory, conserva sorgenti/hash nel journal e ricontrolla il fingerprint prima del dispatch dei tool nativi. Una proposta generata con istruzioni superate viene chiusa senza esecuzione e torna al modello con contesto aggiornato; i documenti non concedono autorizzazioni. `--context` e `--max-total-tokens` applicano una stima esplicita su byte JSON e framing; non è tokenizzazione esatta né limite superiore provato. Un rifiuto lascia `waiting_context` senza inviare la richiesta. `agent-context-store`, `agent-context-cli` e `agent-context-tmux` verificano scope, file non validi, nuove istruzioni, patch sospese prima dell'esecuzione, budget e provenienza dei conteggi. La compattazione recuperabile e lo storage degli artefatti sono implementati nel percorso comune; la quota condivisa è ora applicata ai percorsi gestiti, insieme a retention e rimozione esplicita.

La compattazione usa richieste al modello senza tool, lo stesso backend e budget condivisi con il run. `--compact` e `/compact` sono espliciti; `--auto-compact` abilita il comportamento automatico nel profilo. La proiezione conserva due bundle recenti, istruzioni e intento utente integri, riferimenti/hash degli originali e predecessore. Un audit e la proiezione corrente sono transazionali; cancellazioni, output non validi o budget esaurito non sostituiscono la proiezione precedente. Sono verificati anche un crash reale del writer tra audit e commit, sorgenti danneggiati, ripresa tmux e compattazione tramite il core nativo sintetico. Non sono qualifiche di qualità del sommario o risparmio su modelli reali.

Gli output catturati voluminosi sono conservati come artefatti privati della sessione, con hash, pubblicazione durevole e riferimenti registrati nella stessa transazione del risultato e del messaggio correlato. `read_artifact` recupera porzioni limitate verificando il file intero; i comandi operatore permettono ispezione anche di oggetti non ancora registrati e pulizia esplicita degli orfani, senza archiviazione. Un allegato alla riconciliazione può conservare il risultato pubblicato prima di un commit fallito. Crash, EFBIG sul solo processo posseduto, dati mancanti/corrotti, recupero tmux e core diretto sintetico sono verificati; non sono prove ENOSPC fisico o inferenza reale. Il tetto dei blob della sessione è ora affiancato dal budget condiviso delle prenotazioni del workspace.

La rimozione esplicita richiede assenza dell’owner e di effetti pendenti: registra un job durevole, ritira la sessione dall’indice, elimina journal e artefatti senza archiviazione e conserva al massimo 128 piccole ricevute per workspace. `removals` mostra le operazioni interrotte, ripetibili con lo stesso ID. Apertura e ripresa non ricreano journal rimossi; tmux elimina solo il pane originale morto, senza finestre aggiuntive. `retention` è disabilitata per default; salva e mostra la policy, mentre `--apply` applica esplicitamente età e protezione delle sessioni più recenti. Crash reali ai cinque confini durevoli, rollback, owner/pending, directory sostituite e corse con resume sono verificati su fixture CPU e tmux reale; non sono prove di perdita di alimentazione o disco pieno fisico.

Il controllo input tmux usa ora attach e decisione del primo client nella stessa coda sincrona, senza hook differito. Quattro client simultanei producono un solo writer; navigazione next/previous/last, selettore tmux e cambio sessione dal launcher rispettano gli observer. Il takeover esplicito interessa solo la destinazione; gli observer non diventano writer quando il proprietario si scollega. La fixture verifica input reale, PID/nonce invariati e journal senza messaggi nuovi su tmux 3.8. La versione minima 3.2 è ora qualificata sui 25 casi tmux esistenti, normalmente e con Clang ASan/UBSan/leak detection: l’[audit](validation/agent-tmux-minimum-audit-2026-10-25.json) conserva i fallimenti del controllo diagnostico e la prova corretta di morte/ripresa senza replay. TTY fisica e SSH/logout restano da qualificare.

La quota condivisa è collegata a creazione, writer comune, richieste al modello, tool e artefatti. `storage` mostra prenotazioni, warning e copertura; `--quota-bytes` configura il progetto e `--adopt` contabilizza esplicitamente le sessioni di sviluppo senza owner. Un rifiuto mantiene `waiting_storage` e richiede prosecuzione esplicita; un comando preparato non viene eseguito finché manca il margine richiesto. Le creazioni interrotte restano conteggiate e si rimuovono con identità completa; il rilascio della quota segue la rimozione durevole dei dati. Le nuove fixture coprono due crash reali del creatore, adozione senza modificare i journal, pressione sull’indice con cleanup disponibile, mancato dispatch e ripresa del comando esattamente una volta. Il budget iniziale da 1 GiB usa prenotazioni conservative; non riserva blocchi del filesystem e non chiude i gate fisici o di costo.

Le continuazioni tmux respinte per quota vengono controllate prima di creare un nuovo run: 256 tentativi senza spazio per la risposta e altri 256 con un comando preparato lasciano invariati journal, prenotazioni, PID e nonce. Aumento della quota e continuazione esplicita eseguono il comando conservato una sola volta. La regressione sul binario precedente è riprodotta con exit CTest 8; dopo la correzione passano le suite complete normali e sanitizer.

Il componente iniziale per i plugin comprende SDK tipizzato, esempio TypeScript compilato in modo strict e runner Node posseduto dal supervisore C. Le due nuove fixture verificano manifest/versioni/dipendenze, hook/contributi, chiamate SDK annidate, scope e registrazioni stabili, timeout con JavaScript occupato, crash ed exit reali e fallimento del cleanup. I pin di sviluppo sono Node 22.23.0 e TypeScript 5.9.3, con lockfile; non si installa o scarica nulla durante un turno. Il prodotto ora integra caricamento esplicito, registro e validatore C, before_tool con policy successiva e journal comune per i tool principali, anche in owner persistenti. Il dispatcher SDK ora collega i tool annidati al journal e alla policy C. Sono integrati anche i percorsi dati degli altri hook, contributi ed eventi di sessione; gli hook e i contributi usano ora gruppi di effetti C anche per le chiamate SDK. In LA07 restano le qualifiche complete di lifecycle/costo e i pacchetti. Il callback annidato della fixture di componente osserva le chiamate senza eseguirle.

La nuova prova di prodotto verifica anche errore terminale distinto da esito incerto, rifiuto di frame non inviati, incertezza dichiarata dal plugin, crash con exit 23 seguito da riconciliazione senza replay, approvazione del comando introdotto da un hook e rifiuto della registrazione cambiata. La sessione tmux conserva lo stato in memoria del plugin dopo chiusura del terminale e tra più run. Tutte le suite complete passano nei build normali e sanitizer; sono fixture CPU, non inferenza reale.

Il nuovo supervisore C17 per job mantiene una copia del lease del writer finché ritira tutti i figli posseduti. Dopo SIGKILL dell’owner, un plugin con JavaScript occupato e i discendenti che creano una sessione di processo separata vengono terminati e raccolti prima di ammettere il recupero. La fixture congela il supervisore per verificare il lock ancora acquisito, rifiuta un resume concorrente e poi controlla esito incerto senza replay. Il processo tmux persistente mantiene il proprio lifetime separato. `lie-agent-child` è un eseguibile first-party costruito e installato accanto a `lie-agent`; non è un demone di sistema. La prova non qualifica perdita di alimentazione, IO kernel non interrompibile o isolamento di plugin ostili.

Il componente C del journal ora usa lo schema 3: conserva le relazioni padre/figlio e aggiunge una tabella autorevole per distinguere i gruppi di callback dai tool proposti dal modello. La classificazione non dipende dal JSON del plugin. Un callback può osservare soltanto un tool già completato della stessa sessione/run, senza cambiarne l'esito; completamento e riconciliazione non aggiungono risposte tool al modello. Preparazione, classificazione, relazione e audit sono atomici. Restano qualificati latch unico della radice, profondità 8 e massimo 64 discendenti, risultati/artefatti/audit transazionali e riconciliazione dal basso. Il recupero chiude come mai eseguiti i callback preparati e conserva l'incertezza di quelli inviati. La nuova fixture provoca quattro uscite reali del writer fra preparazione, risultato, riconciliazione e recupero, verificando rollback di journal e latch. I draft 1/2 rimangono leggibili senza migrazione e il writer conserva storia e relazioni aggiornandoli; due binari precedenti reali rifiutano lo schema 3. Le fixture di prodotto collegano ora questi gruppi al dispatcher SDK dei callback, con TypeScript compilato e qualifiche separate HTTP/tmux/core sintetico. Il gate migrazioni di una versione distribuita resta aperto.

Le chiamate context.tools.call dei tool TypeScript passano ora da validatore, hook di proposta, istruzioni di progetto e autorizzazioni C prima del dispatch. Sono supportati tool nativi, altri plugin e lo stesso plugin, con code SDK per scope e operazioni rientranti correlate al parent_call. Il budget di 64 discendenti e profondità 8 e la deadline della radice si applicano anche ai figli nativi; un errore o un’incertezza non viene cancellato da un catch JavaScript. Sono qualificati Promise.all, lavoro non atteso, trasformazione read→command senza autorizzazione implicita, guida specifica di directory, artefatti e range, timeout condiviso, crash 23 e riconciliazione senza replay. Una PTY chiusa durante un comando SDK conserva owner e stato del modulo. Anche gli hook di proposta possono chiamare il dispatcher SDK attraverso gruppi di effetti C, con autorizzazione indipendente, budget e deadline condivisi. I callback puri non creano gruppi; notifiche di sessione e cleanup restano senza SDK. Un runtime privo della capability nested_operations=1 viene rifiutato prima della richiesta al modello.

Sono attivi i quattro hook del profilo e i contributi prompt/context, anche durante la compattazione: il core valida la proiezione dei messaggi, preserva catalogo/limiti/autorizzazioni e ricalcola il budget. Il journal conserva il turno originale del backend e la risposta trasformata; il testo mostrato come risposta finale deriva dalla proiezione validata. after_tool osserva un risultato già committato e può aggiungere una vista, senza riscrivere l’effetto. La coda durevole viene pubblicata dopo tutte le risposte tool del bundle; un crash durante la pubblicazione conserva la coda senza replay. Sono qualificati anche il plugin workspace-audit compilato, eventi session.started/run.started/run.finishing/session.stopping e continuità del modulo tmux durante un hook. I quattro hook e i contributi prompt/context possono ora usare chiamate SDK gestite: la prima chiamata crea un gruppo durevole, i figli attraversano la policy C e l’incertezza richiede riconciliazione senza replay. Sono qualificati anche il crash reale con exit 23, gruppi annidati di osservazione, limiti/deadline e continuità del modulo tmux tra run. Le viste SDK prodotte prima della richiesta vengono pubblicate e incluse prima del budget; quelle della risposta finale vengono conservate prima della chiusura riuscita del run.

I componenti C MCP stdio e Streamable HTTP implementano i profili 2025 e 2026 previsti, con selezione tramite discovery o profilo esplicito, framing e notifiche limitati. Il trasporto HTTP comprende JSON/SSE, verifica TLS, header specchiati/codificati, sessioni legacy e cancellazione distinta per revisione. Il componente header conserva lo schema ammesso per ciascun tool; questo non concede autorizzazioni né costituisce validazione completa del dialetto. Lo stdio verifica retirement effettivo e lease mantenuto dopo la morte dell’owner; la chiusura HTTP prova soltanto il ritiro del trasporto locale. Fixture indipendenti verificano lifecycle, errori e guasti; non sono interoperabilità con un server MCP upstream né integrazione di prodotto. La CLI accetta ora --mcp con peer e classi di effetto esplicite; profilo e identità del catalogo sono conservati per la ripresa. Tool nativi, TypeScript e MCP condividono registro, validazione dopo gli hook, policy e journal, anche nei figli SDK. tools/list gestisce cursori opachi, inclusi quelli vuoti; contratti non supportati vengono esclusi singolarmente. Un cambio di identità rifiuta la proposta preparata senza eseguirla. Le risposte MCP restano dati dentro un envelope C; risultato incompleto/non valido o interruzione dopo invio conservano l’incertezza senza replay. Una prova HTTP persistente ha riprodotto un reinvio interno di libcurl: connessioni HTTP/1.1 nuove e non riutilizzabili eliminano quel percorso, con regressione su una mutazione osservata una sola volta. Le credenziali nominate arrivano all’owner tmux via IPC privato e possono essere aggiornate da un attach inattivo; riaprire un peer autenticato invalida prudentemente le vecchie preparazioni. Sono qualificati anche SDK TypeScript compilato, core diretto sintetico e continuità tmux. Sono ora disponibili i cataloghi resources/list, resources/templates/list e prompts/list, anche da peer senza tool, e la selezione esplicita tramite --mcp-context o comando del terminale persistente. Il batch valida tutti gli argomenti prima delle letture e conserva un messaggio di dati e una ricevuta di provenienza nella stessa transazione; i ruoli remoti dei prompt restano etichette. Sono qualificati errori parziali, payload binari, cancellazione, rollback, budget del contesto e ripresa senza refetch. Il componente raw C delle notifiche aggiunge uno stream persistente accanto alla richiesta ordinaria: stdio multiplexato, HTTP separato, conferma/filtro/ID 2026 e GET/sottoscrizioni risorsa legacy. La fixture indipendente verifica notifiche inattive e durante una richiesta trattenuta, cancellazione e chiusura effettiva, guasti di protocollo e più di otto risposte legacy sequenziali. Il registro di prodotto ora attiva e pompa gli stream, anche senza terminali collegati. watch_resources indica URI esplicite senza lettura automatica del contenuto. Il refresh pubblica insieme tool/risorse/prompt solo dopo la validazione dell’intero candidato e conserva i peer e gli epoch delle credenziali. TTL e invalidazioni sono verificati all’accesso, senza letture periodiche inattive. Vecchie preparazioni vengono rifiutate; una risposta del modello generata con un catalogo superato resta nell’audit senza eseguire i suoi tool e consuma il normale budget del run. Sono qualificati anche errori multi-peer, recupero senza riavvio, controllo IPC limitato, chiusura della shell e percorso nativo sintetico. Il sottoinsieme di schema dichiarato è qualificato. Le nuove prove HTTP401/403 verificano una mutazione già applicata durante un watch attivo: il trasporto C ritira lo stream locale, conserva l’effetto incerto e richiede riapertura con credenziali aggiornate e riconciliazione esplicita. Una successiva lettura usa il nuovo epoch senza ripetere la mutazione; l’owner tmux mantiene PID/nonce dopo chiusura del terminale. Sono qualificati anche il core diretto sintetico, i corpi di errore redatti e il rifiuto di un risultato di successo dentro uno status di diniego. Restano costo sostenuto e server upstream 2026. LA08 non è concluso.

È ora qualificato il profilo 2025 contro codice di protocollo e trasporto non modificato dello **SDK Python MCP 1.26.0**, con handler di dominio di test. Sono verificati stdio, Streamable HTTP con risposte JSON/SSE, negoziazione esplicita/automatica, contesto selezionato, progressi, risultati e perdita del server dopo una scrittura osservata una sola volta. La prova tmux mantiene PID, nonce e sessione SDK dopo la chiusura del terminale; la variante nativa rimane sintetica. Le prove hanno corretto nel C la classificazione del SIGTERM richiesto e la correlazione dei progressi sul GET legacy. Archivi e payload già presenti sono verificati contro pin ufficiali, senza installazioni o modifiche alla cache; l’interprete SDK è esplicito e distinto da quello di CTest. Il profilo 2026 è qualificato separatamente con lo SDK TypeScript ufficiale 2.3.1 già presente; la composizione Python SDK 2.3.0 acquisita rimane non qualificata per dipendenze mancanti. Il [contratto di interoperabilità](../reference/AGENT.md#upstream-mcp-sdk-interoperability-qualification) riporta il perimetro effettivo e i limiti.

Il registro C conserva ora una cache privata e solo in memoria per le risposte `resources/read`: al massimo sedici elementi e 1 MiB di dati codificati/URI, oltre all’overhead JSON limitato. Chiavi esatte per peer/URI, protocollo e credenziali dell’owner impediscono riusi tra contesti differenti; anche lo scope pubblico resta locale. TTL e scadenza partono dalla ricezione e non generano polling. Notifiche, refresh del catalogo, tool inviati e batch falliti/cancellati invalidano i dati. Le copie sono indipendenti e il journal distingue peer/cache mantenendo l’hash del risultato originale. Prompt e tool fanno sempre richieste proprie. La nuova fixture verifica entrambi i protocolli e trasporti, namespace, tipi non validi, scadenza, cancellazione e limiti; la prova tmux dimostra il riuso della risorsa dopo chiusura del terminale, con prompt fresco e nessuna richiesta aggiuntiva al modello. Questo non qualifica costo sostenuto o utilità su modelli reali.

La discovery moderna ora rinnova le capacità scadute durante l’accesso ai metadati, con la stessa funzione C per gli hint di cache dei cataloghi e delle risorse. I nuovi cataloghi e le capacità sono pubblicati insieme; un errore multi-peer non ammette candidati parziali. Il ritiro di una capacità elimina le registrazioni corrispondenti e aggiorna i filtri delle notifiche mantenendo il peer; il ritorno resta vincolato alla policy locale. TTL, etichette e istruzioni auto-dichiarate non cambiano la generazione dei contratti e non concedono autorità. Il controllo legacy non ripete initialize. Sono qualificati cancellazione prima dell’invio, rollback, dati non validi e rifiuto di resultType nullo; la prova tmux a TTL zero mantiene PID/nonce dopo detach e produce richieste al modello senza i tool ritirati. L’interoperabilità upstream 2026 è qualificata nella matrice SDK separata; il costo prolungato resta aperto.

Per LA09 è qualificato il componente autonomo reale `@earendil-works/pi-codemode` 1.4.0 con `quickjs-wasi` 3.6.2 e Node 22.23.0, attraverso il runner C. Gli archivi npm e i 91 file già presenti sono verificati byte per byte senza installazioni; pin e lockfile identificano gli artefatti pubblicati, senza attribuire loro un gitHead assente. L’host separato impone 32 MiB di heap QuickJS, 60 secondi, 64 tentativi di chiamata, 32 KiB di sorgente e 64 KiB di risultato, con troncamenti espliciti. Attende le chiamate C già inviate e l’uscita effettiva del worker prima del risultato; lo slot non viene liberato dal solo timeout. Sono provati VM reale, bridge sequenziale/Promise.all, rifiuti, timeout/OOM, quote, dati non validi, riuso, pin e ritiro del processo. Lo store è locale all’esecuzione.

Il prodotto ora espone `codemode` con un profilo esplicito a cinque campi e lo collega a registro, policy, budget e journal comuni C. Ogni figlio nativo, TypeScript o MCP conserva la propria autorizzazione e identità nel grafo degli effetti. Hash di profilo/host/pin/manifest entrano nella generazione del contratto; una modifica richiede riapertura esplicita. Le composizioni qualificate hanno 74 test standalone e 91 con core condiviso, in build normali e ASan/UBSan. Le fixture di prodotto verificano composizione mista HTTP e core nativo sintetico, rifiuti dopo hook, schema, profili non validi/obsoleti, incertezza remota non cancellabile dallo script e cancellazione con exit osservato del figlio e wrapper incerto. Nella prova tmux il comando termina una sola volta dopo chiusura del terminale; PID/nonce e stato TypeScript rimangono, mentre quattro esecuzioni usano quattro VM effettivamente ritirate, anche dopo errore dello script. Stop/resume non ripete lo script. I criteri di implementazione LA09 sono ora qualificati: script misto, effetti durevoli e quote/errori/cancellazioni con retirement effettivo, incluse perdita dell’owner e ripresa senza duplicazioni. La prova tmux chiude il terminale prima di SIGKILL e crea una nuova identità dopo il crash; restano distinti gli esiti effettivi dei figli. L’[audit dei criteri LA09](validation/agent-codemode-implementation-audit-2026-10-24.json) mantiene separati implementazione e gate di distribuzione. Costo/risorse, utilità con modelli reali e packaging restano nei gate LA11. L’[audit MCP](validation/agent-mcp-contract-audit-2026-10-24.json) distingue il sottoinsieme di schema già qualificato dalla qualifica di rifiuto/recupero delle credenziali e dalla matrice upstream/costo ancora aperta; OAuth interattivo resta fuori dall’alpha.

Per LA10 è ora disponibile il consumer C17 mDNS con comando discover, directory limitata e probe esplicito di un peer tramite GET di readiness/catalogo. Il consumer usa l’SDK pubblico ABI 1 al pin già esistente, senza importarne l’implementazione. Sono qualificati copie dei dati presi in prestito, TXT completo e contratti, IPv4/IPv6/interfacce, duplicati, record non aggiornati, quote, risultati parziali e rifiuti di dipendenza/ABI. Il probe non trasferisce credenziali, non usa proxy o redirect e non dichiara identità o inferenza. Le composizioni correnti hanno 74/91 test passanti normali e sanitizer; sono fixture controllate senza contatto Avahi/LAN. Il publisher del branch esistente è ora adattato al server attuale: feature opzionale, listener IPv6, readiness pubblica, ritiro e lifetime del timer posseduti. Otto prove mirate normali e sanitizer qualificano publisher/HTTP/consumer IPv6 e regressioni native/tmux; quattro binari reali verificano anche SDK disabilitato e DSO con major incompatibile. Il primo fault sanitizer ha rilevato una perdita di 48 byte nel cleanup del response store dopo errore di avvio del worker; il rilascio è corretto e le prove passano. Le fixture confinano i bind a loopback e non qualificano Avahi/LAN. La scelta esplicita nel launcher è ora implementata per new/run e New nel selettore: readiness/catalogo devono confermare il modello richiesto; profilo e ricevuta durevoli precedono il dispatch. Le credenziali richiedono un riferimento esplicito e la ripresa conserva l’endpoint senza nuova scansione. La qualifica fisica LAN/ritiro annuncio resta in LA11/G06.


L'osservazione SSE locale autenticata è ora implementata nell'owner C, opzionale e disattivata per default. Il listener loopback usa una credenziale indipendente per epoca, con file privato e locator ottenuto via IPC verificato. Snapshot e cursore condividono la frontiera durevole; il replay limitato non trattiene prestiti del modello o transazioni SQLite durante l'output. Sono qualificati autenticazione, parser, scritture non committate, omissione/rilettura dei payload grandi, heartbeat effettivo, limiti di memoria/record/client, client lenti e sostituzione dell'owner. Foreground e tmux continuano il run trattenuto dopo disconnessione dell'osservatore; il retirement nativo sintetico resta osservabile fino al retry esplicito e conserva l'exit effettivo. Le suite complete passano 74/91 nei build normali e sanitizer. L'[audit LA10](validation/agent-discovery-observation-audit-2026-10-25.json) chiude i criteri implementativi, mantenendo aperti tutti i gate di rilascio e la qualifica LAN fisica separata.


LA11 dispone ora dei componenti installabili base e TypeScript, con archivi TGZ/SHA256, manuale provvisorio, esempi inerti, metadati della build e licenze MIT/Ryu. Le installazioni per componente e DESTDIR non includono il server né dati di sessione. Le prove eseguono i binari estratti, i comandi tramite helper, tmux e il plugin compilato. Due build Release, normale e Clang ASan/UBSan, verificano anche sostituzione e ritorno a un precedente binario di sviluppo realmente distinto, con journal schema3 e nessuna ripetizione degli effetti. Un profilo foreground incompleto in JSONL ora produce una diagnostica stderr, senza nuove richieste/eventi. L'[audit dei pacchetti](validation/agent-package-audit-2026-10-25.json) conserva i limiti: nessuna promessa di downgrade di versioni pubblicate, nessun runtime numerico reale o installazione di sistema. Il componente codemode è ora installabile con payload e notice fissati, staging offline e profili privati espliciti. Le prove dei tre archivi eseguono QuickJS con figli C/TypeScript, rifiutano byte alterati e Node assente prima delle richieste al modello e conservano il profilo attraverso stop/resume tmux fra prefissi senza ripetere effetti. L’[audit del pacchetto codemode](validation/agent-codemode-package-audit-2026-10-25.json) riporta hash, controlli sui profili e rifiuto dello staging incompleto. Restano inventario completo del target/Node esterno, costo, migrazioni pubblicate e qualifica del target.

LA01–LA06 sono **in corso**, senza chiusure implicite: restano baseline finale e pin completi, qualificazione nativa con provider/modello reale, qualifica ENOSPC fisico/perdita di alimentazione, costo prolungato della contabilità, fault injection ulteriori, qualificazione della compattazione con modelli reali e tokenizzazione preventiva esatta, TTY fisica, SSH/logout e profili di modelli reali. LA07 è in corso per lifecycle/costo e qualifica del target; LA08 è completa nei criteri implementativi con entrambe le revisioni e i trasporti verificati contro SDK upstream reali, LA09 è completa nei suoi criteri implementativi, con qualifica CPU separata dai gate di distribuzione, mentre LA10 è completa nei criteri implementativi e LA11 è avviata con la qualifica parziale dei pacchetti; LA12 e tutti i gate della prima distribuzione rimangono aperti. tmux non è installato nel PATH del sistema: la qualifica usa un build locale da sorgente ufficiale in directory temporanea, con dipendenze già presenti. Nessun pacchetto è stato installato e nessuna prova GPU o distribuzione è stata eseguita. Il completamento dell'intera alpha resta l'obiettivo, compresi modo diretto, estensioni, discovery, SSE e pacchetti.

La matrice MCP upstream è ora completa per i criteri LA08: SDK Python 1.26.0 per il profilo 2025 e SDK TypeScript ufficiale 2.3.1 per il profilo 2026, entrambi su stdio e HTTP JSON/SSE. I byte dei pacchetti esistenti sono verificati contro archivi ufficiali, senza installazioni o modifiche alla cache; il C del prodotto non importa codice SDK. Le prove coprono contesto selezionato, tool, header e risultati moderni, credenziali, crash con effetto incerto senza replay e notifiche durante una chiamata trattenuta dopo chiusura della PTY. Lo SDK HTTP 2026 crea un’istanza per richiesta, conservando processo peer e owner LIE; stdio conserva l’istanza della connessione. L’[audit upstream](validation/agent-mcp-upstream-audit-2026-10-25.json) mantiene separati questi criteri da costo prolungato, modelli reali e gate di distribuzione.

La qualifica finita delle risorse completa ora 1.728 cicli su 12 casi Release, con owner persistenti HTTP/nativo sintetico, tool C, approvazioni dei comandi, hook/SDK, MCP upstream e codemode. PID/start e numero di FD a riposo restano invariati; cancellazione, uscita dei processi e rilascio dei lease sono misurati. La campagna ha riprodotto il superamento del frame before_request: il C ora rifiuta prima dell’invio con waiting_context, mantenendo il runner; la compattazione automatica usa lotti ordinati e conserva offset/hash e budget condivisi. L’[audit risorse](validation/agent-resource-qualification-audit-2026-10-25.json) distingue queste prove dai gate reali e fisici. Tutte le suite complete passano 74/91, anche sanitizer, oltre a 87 nel nuovo Release con mDNS disabilitato. I [pacchetti aggiornati](validation/agent-resource-package-audit-2026-10-25.json) contengono la correzione e sono rieseguiti nei prefissi privati. I gate originali restano aperti.

## Risultato atteso della prima versione

Un utente avvia lie-agent in un repository e vede le sessioni del progetto, con stato del lavoro e terminali collegati. Può ricollegarsi oppure crearne una scegliendo un server configurato o scoperto sulla LAN, oppure il motore LIE incorporato. L'agente legge le istruzioni del progetto, cerca i sorgenti pertinenti, modifica una funzione, esegue i test consentiti e presenta diff ed esiti. Può richiamare un plugin TypeScript o un server MCP attraverso lo stesso registro dei tool. La chiusura della shell lascia proseguire il processo nella sessione tmux; un crash durante un effetto lascia un'incertezza esplicita nel journal.

La CLI deve funzionare anche nella console TTY Linux senza desktop. Testo, diff, conferme ed errori restano utilizzabili senza immagini, mouse o colori. L'esecuzione non interattiva produce eventi JSONL e codici di uscita documentati; quando manca un'autorizzazione richiesta dalla policy, restituisce uno stato esplicito senza attendere input invisibile.

| Area | Inclusa in 0.1.0-alpha.1 | Confine iniziale |
| --- | --- | --- |
| Interfaccia | CLI interattiva, comando singolo, JSONL, scelta backend, gestione sessioni e configurazione | Un utente locale; Linux; nessun desktop necessario. |
| Inferenza | Adapter HTTP e adapter LIE nello stesso processo, sulla stessa tabella di operazioni C | HTTP iniziale tramite Chat Completions con streaming; capacità certificate per coppia provider e modello. |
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

tmux conserva la continuità del processo finché host e processi restano vivi. Dopo un riavvio della macchina o la perdita del processo si usa il journal per recuperare la conversazione e gli esiti; non si promette di riprendere la stessa esecuzione numerica. La qualificazione include la chiusura dell'ultima shell SSH e dichiara eventuali vincoli della politica di logout dell'host. Nessuna modifica automatica ai servizi di login è prevista.

Più sessioni possono esistere nello stesso workspace, ma gli effetti dei tool gestiti sono serializzati con un lock condiviso tra i processi dell'agente e precondizioni sul contenuto. Un crash del proprietario rende visibili gli effetti incerti prima di ammettere altre scritture potenzialmente in conflitto. La presenza di più sessioni tmux non moltiplica le risorse disponibili del modello: l'ammissione rimane nel motore; il selettore non carica modelli e il distacco non provoca automaticamente scaricamento o cancellazione.

## Base esistente e riuso

| Componente | Base verificata | Azione |
| --- | --- | --- |
| Studio | Worktree `feature/synapse-lie-agent-feasibility`, base `b8af328a0ab3d3d125f5b07b40719fb6fb26bbfb` | Conservare gli studi e riconciliarli con la base di integrazione prima di implementare. |
| LIE sviluppato | `develop@98c3a6f409f7f4a01d1b70cd8df07802fb20f181` al controllo del 24 ottobre | Usare core, eventi, ammissione e validazione dei tool condivisi. Lo studio è precedente a questo commit. |
| Publisher mDNS | `feature/mdns-publisher@b748950f32d79792c28eb912b9a186691d4a73f4`, quattro commit fuori da develop e nessun worktree attivo | Publisher/listener adattati in questo worktree e fixture mirate qualificate; merge Git Flow e qualifica fisica LAN restano distinti. |
| Libreria mDNS | `libsynapse-mdns@40b26675136eaea382c990edda7616b7bea33a63`, API 1 | Consumare l'SDK indipendente; il browse attuale è sincrono e finito. |
| API di inferenza | Core C e Chat Completions con eventi semantici e tool validati | Costruire adapter del ciclo agentico, mantenendo proprietà numerica e scheduling nel motore. |
| Eventi HTTP | Scritture limitate e prestiti; osservatori delle Responses conservate | Riutilizzare i meccanismi applicabili; il journal RAM delle Responses non è il journal durevole dell'agente. |
| Codemode | Pacchetto autonomo `@earendil-works/pi-codemode` | Riutilizzare il componente, senza incorporare il ciclo dell'agente Pi. Fissare revisione, lockfile e licenze in LA01. |

I [contratti di inferenza e connessione](SYNAPSE-LIE-AGENT-INFERENCE.md) restano la base tecnica. Gli studi [Harness](SYNAPSE-LIE-AGENT-HARNESS-REVIEW.md) e [agente nativo](SYNAPSE-LIE-AGENT-DS4-REVIEW.md) descrivono riferimenti e limiti. Il codice DS4 rimane fuori dal perimetro di modifica.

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

La proposta usa un journal strutturato transazionale, con SQLite come candidato C da qualificare, e artefatti esterni referenziati per contenuto. Ogni sessione ha il proprio database e un solo writer, protetto da lock contro avvii o resume concorrenti. Un piccolo indice di progetto aggiorna transazionalmente le associazioni fra workspace, sessione e istanza tmux; si riconcilia con journal e processi dopo un'interruzione. I dati risiedono nello storage privato dell'utente, fuori dai file versionati del progetto. Il journal mantiene la fonte durevole della storia, distinta dallo scrollback del terminale. Persistenza e migrazioni non bloccano il loop numerico; formato, durabilità e coordinamento tra sessioni si chiudono in LA02.

Le registrazioni distinguono intenzione, autorizzazione, dispatch, esito osservato, risultato durevole e consumo nel dialogo. L'intenzione di un effetto deve essere durevole prima del dispatch. Un crash fra dispatch e risultato può lasciare `outcome_unknown`: il recupero verifica l'effetto o richiede una scelta, senza eseguirlo nuovamente per semplice assenza del risultato.

La ripresa ricostruisce la conversazione dal journal e rende visibili compattazioni, artefatti mancanti e incompatibilità. I sommari conservano riferimenti agli originali e una versione della proiezione. Un checkpoint numerico futuro può accelerare questa ricostruzione, ma non sostituisce il journal degli effetti. Il writer deve fermare nuove operazioni con effetti quando non può più garantire la registrazione richiesta.

### Plugin TypeScript e codemode

Il primo SDK comprende manifest e versione API, dipendenze risolte in build, registrazione di tool, contributi al prompt e al contesto, hook prima e dopo richiesta o tool, eventi di sessione e cleanup. Ordine, deadline, gestione degli errori e ambito di ogni hook sono definiti. Il core valida i risultati degli hook e riapplica la policy dopo una trasformazione degli argomenti.

Il runner Node separato carica JavaScript compilato da TypeScript; la versione del runtime è fissata nel pacchetto. I plugin iniziali sono fidati: separare i processi gestisce i guasti, ma non confina da solo gli accessi diretti del plugin al sistema. Le operazioni offerte dall'SDK attraversano sempre il core. Il caricamento di plugin ostili richiede una fase distinta di confinamento.

Il componente Pi esegue JavaScript del modello in QuickJS/WASM e può essere usato autonomamente. Il manifest esaminato su `main` dichiara `1.4.0`, Node `>=22.19.0` e `quickjs-wasi` `3.6.2`; questo non identifica una release già congelata per LIE. Il contratto upstream distingue il risultato di cancellazione dall'uscita effettiva del worker. [Componente](https://github.com/earendil-works/pi/tree/main/packages/codemode), [manifest](https://github.com/earendil-works/pi/blob/main/packages/codemode/package.json).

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

Il primo incremento da implementare è **LA01–LA04**: CLI C con avvio dentro tmux e attach/detach, journal, un tool di lettura, una patch controllata, un comando e adapter HTTP. È una prova completa del ciclo su cui costruire il resto. Il rilascio 0.1.0-alpha.1 richiede anche il selettore completo, il modo diretto, le estensioni e i gate di LA11; il primo incremento non viene presentato come prodotto già completo.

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
| Sessioni persistenti, requisito confermato | tmux nella prima alpha, selettore per worktree/cartella, journal per sessione; versione e dettagli del launcher da qualificare | LA01–LA03, completamento LA06, gate G07 |
| Node e codemode | Runtime Node compatibile, pacchetto autonomo con revisione e lockfile fissati | LA01, conferma lifecycle in LA09 |
| Journal e validazione degli schemi | Writer C transazionale, SQLite candidato; validator con dialetto dichiarato | LA02 |
| Profili MCP | 2025-11-25 e 2026-07-28, stdio e Streamable HTTP, credenziali configurate | LA01 per il perimetro, LA08 per l'interoperabilità |
| Integrazione mDNS | Riutilizzare il branch publisher; browse finito nella alpha | LA10 |
| Quote e supporto delle piattaforme | Valori iniziali sopra; pubblicare solo combinazioni verificate | LA11 |
| gRPC e checkpoint remoti | Seconda fase con contratti e dipendenze qualificati | LA13, LA15 |

Il server MCP resta escluso dal piano corrente anche nelle fasi successive; un'eventuale futura necessità richiederà un nuovo requisito.

Aggiornamento target `.161`, 25 ottobre: gli archivi esatti base/TS/codemode,
SSH con disconnessione/ripresa, ENOSPC reale su tmpfs privata e MCP SDK2.3.1
passano normalmente e con ASan/UBSan/leak detection. L’[audit target](validation/agent-target161-qualification-audit-2026-10-25.json)
conserva i fallimenti e distingue queste prove CPU da inferenza, disco
persistente e logout dell’ultima shell SSH. La finestra autorizzata di60minuti
con lease esclusive e stop/ripristino di `llama-router.service` è stata eseguita
ed è ora chiusa; non ha completato G02 e non autorizza altre finestre.

Aggiornamento qualifica nativa `.161`: corretti compilazione GCC15, ordine di
link e gestione di shard iniziali solo metadata. Il binding dell’output usa
l’indice completo del modello attraverso descrittori C, senza esporre tipi
upstream. Il tentativo reale genera testo, ma non esegue la lettura proposta:
il percorso assoluto è rifiutato prima dell’esecuzione; il turno seguente
supera il limite di chiamate. G02 resta aperto e HTTP non è stato eseguito.
Il candidato successivo chiarisce percorsi relativi e una chiamata per turno,
anche senza AGENTS.md; cinque test mirati passano normalmente e con sanitizer.
La finestra di60minuti è chiusa con servizio ripristinato e lease libere.
L’[audit](validation/agent-target161-native-build-audit-2026-10-25.json) conserva
le prove e il [piano successivo](validation/agent-target161-gpu-followup-plan-2026-10-25.json)
richiede una nuova autorizzazione limitata a15minuti.

Aggiornamento CPU del candidato corrente: G01 è superato nel perimetro CPU,
con84 casi normali e84 ASan/UBSan/leak detection coperti da aggregati conservati
e ripetizioni mirate. La race del programma di misura durante l’uscita del
processo è corretta e riprodotta con un figlio vivo non ispezionabile; il codice
C di produzione non cambia rispetto al candidato precedente. Sei archivi
base/TypeScript/codemode aggiornati passano anche su Pop!_OS nativo, in prefissi
privati, con tmux e ritorno al precedente checkpoint di sviluppo senza replay.
L’[audit corrente](validation/agent-target161-current-cpu-audit-2026-10-25.json)
mantiene separati i gate restanti, le misure storiche e le limitazioni. I pacchetti
CPU non contengono provider nativo o mDNS. Il riesame puntuale chiude anche
G03 e G04 nel perimetro CPU: le prove correnti di crash, schema, writer ed
estensioni si affiancano alle evidenze ENOSPC e SDK2025 dei componenti invariati,
conservandone host e sorgente originali. G05 è superato nel perimetro CPU
finito: otto casi correnti normali/sanitizer misurano cancellazione e retirement
per fase, senza attribuire al candidato i tempi storici dei1728 cicli.
Nel precedente audit CPU G02/G06/G07/G08/G09 erano aperti. La successiva
autorizzazione del proprietario ha consentito la copia esatta dei28 file SDK
(113062 byte) al pin registrato, senza cronologia Git o credenziali. Il pilot
fisico sulla Wi-Fi della .161 e l'osservatore esterno qualificano annuncio,
discovery C, readiness503 senza modello, timeout limitato e ritiro con nuove
scansioni prive dell'istanza. Sei test mirati normali e sei ASan/UBSan/leak
passano. G06 è superato nel perimetro LAN finito; l'evizione tra generazioni
resta una prova C distinta dal ritiro fisico. G02/G07/G08/G09 restano aperti.

Preparazione G09: il driver di qualifica ora esegue due difetti C17 controllati
con tool singoli e codemode, verificando patch attesa, effetti reali e test
indipendenti. Otto compiti con endpoint sintetico, normali e sanitizer,
qualificano il programma di misura sulla .161; non chiudono G09 e non
dimostrano risparmi del modello. Il followup GPU preparato comprende entrambe
le strategie nei due backend, senza modelli concorrenti e con nuova ammissione
RAM/GTT per ciascun caso nativo. La finestra da15minuti è stata autorizzata,
eseguita e chiusa senza estenderne la scadenza. I tre tentativi falliscono per
timeout75/120secondi o esaurimento delle otto richieste: il caso nativo applica
la patch, compila ed esegue il test con successo, ma non produce la risposta
finale; quello HTTP applica e compila, poi scade prima del test finale.
Nessun caso completo o risparmio codemode è qualificato. Il prompt più diretto
supera altre quattro prove normali e quattro sanitizer con peer sintetico.
Il servizio è ripristinato, i lease sono liberi e i pesi invariati. L'[audit
del followup](validation/agent-target161-approved-followup-audit-2026-10-25.json)
conserva gli esiti. Un [piano pronto da30minuti](validation/agent-target161-final-gpu-plan-2026-10-25.json)
prevede otto casi da180secondi e link nativo con SDK mDNS, ma richiede una nuova
autorizzazione; quella da15minuti è scaduta. L’[audit
del driver](validation/agent-usefulness-driver-audit-2026-10-25.json) conserva
anche i tentativi falliti o esclusi dalla qualifica. I tempi puri del modello
e del solo trasporto restano sconosciuti; gli intervalli osservati sono
etichettati con la loro definizione, senza dichiarazioni di incremento PP/TG.
