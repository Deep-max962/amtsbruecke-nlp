# Error analysis: wrong first page of the English pipeline (Q-MT, three lists + RRF + reranker)


## smteb: 125 wrong first pages of 356 questions

| cause                         |   questions |
|:------------------------------|------------:|
| a related service was chosen  |          65 |
| translation lost the key term |          40 |
| other                         |          11 |
| hard in German too            |           9 |

| stage                            |   questions |
|:---------------------------------|------------:|
| reranker put another page first  |         123 |
| gold not among the 20 candidates |           2 |


### a related service was chosen

- EN: What do I have to pay attention to when I buy a taxi or car rental company?
  - DE original: Worauf muss ich achten, wenn ich ein Taxi- oder Mietwagenunternehmen gekauft habe?
  - system German query: Worauf muss ich achten, wenn ich ein Taxi oder eine Autovermietung kaufe?
  - gold: Übertragung eines Taxi- oder Mietwagenunternehmens | chosen: Übertragung eines Taxi- oder Mietwagenunternehmens
- EN: What requirements do I have to meet if I want to open a purchased taxi or car company?
  - DE original: Welche Voraussetzungen muss ich erfüllen, wenn ich ein gekauftes Taxi- oder Mitwagenunternehmens eröffnen möchte?
  - system German query: Welche Anforderungen muss ich erfüllen, wenn ich ein gekauftes Taxi oder ein Autounternehmen eröffnen möchte?
  - gold: Übertragung eines Taxi- oder Mietwagenunternehmens | chosen: Übertragung eines Taxi- oder Mietwagenunternehmens
- EN: Where can I call if I like to trade my apartment?
  - DE original: Wo kann ich anrufen, wenn ich meine Wohnung Tauschen mag?
  - system German query: Wo kann ich anrufen, wenn ich meine Wohnung tauschen möchte?
  - gold: Wohnungsbörse | chosen: Wohnungsbörse
- EN: When can I join the apartment exchange?
  - DE original: Wann kann ich bei der Wohnungstauschbörse mitmachen?
  - system German query: Wann kann ich an der Wohnungsbörse teilnehmen?
  - gold: Wohnungsbörse | chosen: Wohnungsbörse

### translation lost the key term

- EN: Are there vocational schools in Munich?
  - DE original: Gibt es in München Berufsoberschulen?
  - system German query: Gibt es Berufsschulen in München?
  - gold: Anmeldung für die Berufsoberschulen | chosen: Schulberatung – Berufliche Schulen
- EN: Can you go to the BOS if you don't have a middle school degree?
  - DE original: Kann man an die BOS, wenn man keinen mittleren Schulabschluss hat?
  - system German query: Kannst du zum BOS gehen, wenn du keinen Mittelschulabschluss hast?
  - gold: Anmeldung für die Berufsoberschulen | chosen: Schulberatung – Berufliche Schulen
- EN: What are the tasks of the supervisors?
  - DE original: Was sind die Aufgaben der Betreuer:innen?
  - system German query: Was sind die Aufgaben der Vorgesetzten?
  - gold: Betreuer-innen für Ferienangebote | chosen: Betreuer-innen für Ferienangebote
- EN: Is there an authorisation requirement for my food business?
  - DE original: Besteht für mein Lebensmittelunternehmen eine Zulassungspflicht?
  - system German query: Gibt es eine Genehmigungspflicht für mein Lebensmittelgeschäft?
  - gold: Zulassung von Lebensmittelunternehmen | chosen: Vorübergehende Gaststättenerlaubnis beantragen

### other

- EN: How much does the registration for the BOS cost?
  - DE original: Was kostet die Anmeldung zur BOS?
  - system German query: Wie viel kostet die Registrierung für das BOS?
  - gold: Anmeldung für die Berufsoberschulen | chosen: Übertragung eines Taxi- oder Mietwagenunternehmens
- EN: What's in the medical exam?
  - DE original: Was kommt in der Heilpraktikerprüfung dran?
  - system German query: Was ist in der medizinischen Untersuchung?
  - gold: Allgemeine Heilpraktikererlaubnis | chosen: Amtsärztliche Untersuchung – Vorbereitungsdienst (Lehramt)
- EN: When will the oral medical examination take place?
  - DE original: Wann findet die mündliche Heilpraktikerprüfung statt?
  - system German query: Wann findet die mündliche ärztliche Untersuchung statt?
  - gold: Allgemeine Heilpraktikererlaubnis | chosen: Reformierte Gesundheitsuntersuchung zur Einschulung
- EN: How long does the medical report for the Magisterium take?
  - DE original: Wie lange dauert das amtsärztliche Gutachten fürs Lehramt?
  - system German query: Wie lange dauert der medizinische Bericht für das Lehramt?
  - gold: Amtsärztliche Untersuchung – Vorbereitungsdienst (Lehramt) | chosen: Reformierte Gesundheitsuntersuchung zur Einschulung

### hard in German too

- EN: When is the appointment for registration at the vocational secondary school?
  - DE original: Wann ist der Termin zur Anmeldung bei der Berufsoberschule?
  - system German query: Wann ist die Anmeldung an der berufsbildenden weiterführenden Schule?
  - gold: Anmeldung für die Berufsoberschulen | chosen: Anmeldung für das Gymnasium
- EN: What is a BOS?
  - DE original: Was ist eine BOS?
  - system German query: Was ist ein BOS?
  - gold: Anmeldung für die Berufsoberschulen | chosen: Schulberatung – Berufliche Schulen
- EN: Do I have to register when I sell date?
  - DE original: Muss ich anmelden, wenn ich Dattel verkaufe?
  - system German query: Muss ich mich registrieren, wenn ich das Datum verkaufe?
  - gold: Zulassung von Lebensmittelunternehmen | chosen: Übertragung eines Taxi- oder Mietwagenunternehmens
- EN: Do I have the right to an appointment for the medical exam?
  - DE original: Habe ich Anrecht auf einen Termin für die Heilpraktikerprüfung?
  - system German query: Habe ich das Recht auf einen Termin für die medizinische Prüfung?
  - gold: Allgemeine Heilpraktikererlaubnis | chosen: Reformierte Gesundheitsuntersuchung zur Einschulung

## s2026: 245 wrong first pages of 332 questions

| cause                                           |   questions |
|:------------------------------------------------|------------:|
| an official form was chosen instead of the page |         116 |
| translation lost the key term                   |          87 |
| hard in German too                              |          26 |
| other                                           |           9 |
| a related service was chosen                    |           7 |

| stage                            |   questions |
|:---------------------------------|------------:|
| reranker put another page first  |         179 |
| gold not among the 20 candidates |          66 |


### an official form was chosen instead of the page

- EN: What do I have to pay attention to when I buy a taxi or car rental company?
  - DE original: Worauf muss ich achten, wenn ich ein Taxi- oder Mietwagenunternehmen gekauft habe?
  - system German query: Worauf muss ich achten, wenn ich ein Taxi oder eine Autovermietung kaufe?
  - gold: Betriebsaufnahme eines Taxi- oder Mietwagenunternehmens | chosen: Informationen-zur-Taxigenehmigung
- EN: What documents do I need to start operating a purchased taxi or rental car company?
  - DE original: Welche Unterlagen benötige ich, um den Betrieb eines gekauften Taxi- oder Mietwagenunternehmens aufzunehmen?
  - system German query: Welche Dokumente benötige ich, um mit dem Betrieb eines gekauften Taxis oder Mietwagenunternehmens zu beginnen?
  - gold: Betriebsaufnahme eines Taxi- oder Mietwagenunternehmens | chosen: Informationen-zur-Taxigenehmigung
- EN: What requirements do I have to meet if I want to open a purchased taxi or car company?
  - DE original: Welche Voraussetzungen muss ich erfüllen, wenn ich ein gekauftes Taxi- oder Mitwagenunternehmens eröffnen möchte?
  - system German query: Welche Anforderungen muss ich erfüllen, wenn ich ein gekauftes Taxi oder ein Autounternehmen eröffnen möchte?
  - gold: Betriebsaufnahme eines Taxi- oder Mietwagenunternehmens | chosen: Informationen-zur-Taxigenehmigung
- EN: What payment methods are available for the payment of the costs of a business registration of a taxi or car rental company?
  - DE original: Welche Zahlungsmethoden stehen für die Begleichung der Kosten einer Gewerbeanmeldung eines Taxi- oder Mietwagenunternehmens zur Verfügung?
  - system German query: Welche Zahlungsmethoden stehen für die Zahlung der Kosten für eine geschäftliche Registrierung eines Taxis oder Mietwagenunternehmens zur Verfügung?
  - gold: Betriebsaufnahme eines Taxi- oder Mietwagenunternehmens | chosen: Informationen-zur-Taxigenehmigung

### translation lost the key term

- EN: What documents do I need to submit for registration at the BOS?
  - DE original: Welche Unterlagen muss ich zur Anmeldung an der BOS vorlegen?
  - system German query: Welche Unterlagen muss ich zur Registrierung beim BOS einreichen?
  - gold: Anmeldung für die Berufsoberschulen | chosen: BAföG – Berufsoberschule (BOS), Vorklasse
- EN: When is the appointment at the BOS?
  - DE original: Wann ist der Termin zur Anmeldung bei der BOS?
  - system German query: Wann ist der Termin beim BOS?
  - gold: Anmeldung für die Berufsoberschulen | chosen: BAföG – Berufsoberschule (BOS), Vorklasse
- EN: Are there vocational schools in Munich?
  - DE original: Gibt es in München Berufsoberschulen?
  - system German query: Gibt es Berufsschulen in München?
  - gold: Anmeldung für die Berufsoberschulen | chosen: einschreibebroschuere-englisch
- EN: Can you go to the BOS if you don't have a middle school degree?
  - DE original: Kann man an die BOS, wenn man keinen mittleren Schulabschluss hat?
  - system German query: Kannst du zum BOS gehen, wenn du keinen Mittelschulabschluss hast?
  - gold: Anmeldung für die Berufsoberschulen | chosen: BAföG – Berufsoberschule (BOS), Vorklasse

### hard in German too

- EN: How much does it cost to register for a taxi company?
  - DE original: Was kostet die Gewerbeanmeldung eines Taxibetriebs?
  - system German query: Wie viel kostet es, sich für ein Taxiunternehmen anzumelden?
  - gold: Betriebsaufnahme eines Taxi- oder Mietwagenunternehmens | chosen: Taxigenehmigung – Erstantrag oder erneuter Antrag
- EN: How long does the probation period at the BOS last?
  - DE original: Wie lange geht die Probezeit an der BOS?
  - system German query: Wie lange dauert die Probezeit am BOS?
  - gold: Anmeldung für die Berufsoberschulen | chosen: Verkehrsverstöße in der Probezeit
- EN: When can I register for the BOS?
  - DE original: Wann kann ich mich für die BOS anmelden?
  - system German query: Wann kann ich mich für das BOS anmelden?
  - gold: Anmeldung für die Berufsoberschulen | chosen: BAföG – Berufsoberschule (BOS), Vorklasse
- EN: Can I register online for the BOS?
  - DE original: Kann ich mich online für die BOS anmelden?
  - system German query: Kann ich mich online für das BOS anmelden?
  - gold: Anmeldung für die Berufsoberschulen | chosen: Anmeldung fabrikneues Fahrzeug oder Tageszulassung

### other

- EN: Will the rents be answered when I exchange an apartment?
  - DE original: Werden die Mieten erhört, wenn ich einen Wohnungstausch durchführe?
  - system German query: Werden die Mieten beantwortet, wenn ich eine Wohnung tausche?
  - gold: Wohnungsbörse | chosen: Mietberatung
- EN: Can I rent my room for help in the household?
  - DE original: Kann ich mein Zimmer gegen Hilfe im Haushalt vermieten?
  - system German query: Kann ich mein Zimmer für Hilfe im Haushalt mieten?
  - gold: Wohnungsbörse | chosen: Hilfe zum Lebensunterhalt
- EN: What do I do if I have already found an exchange partner?
  - DE original: Was mache ich, wenn ich bereits eine*n Tauschpartner*in gefunden habe?
  - system German query: Was mache ich, wenn ich bereits einen Austauschpartner gefunden habe?
  - gold: Wohnungsbörse | chosen: Talents4Munich – Mentoring, Networking, Coaching
- EN: Which identification documents can be presented as proof of application for a passport?
  - DE original: Welche Ausweisdokumente können als Nachweis bei der Beantragung eines Reisepasses vorgelegt werden?
  - system German query: Welche Ausweise können als Nachweis für die Beantragung eines Reisepasses vorgelegt werden?
  - gold: Reisepass | chosen: Reiseausweis für Ausländer

### a related service was chosen

- EN: What do I do with the dog tax tag when I register the dog?
  - DE original: Was mache ich mit der Hundesteuermarke, wenn ich den Hund abmelde?
  - system German query: Was mache ich mit dem Hundesteuer-Tag, wenn ich den Hund registriere?
  - gold: Abmeldung eines Hundes | chosen: Anmeldung eines Hundes
- EN: How often do I have to pay the dog tax?
  - DE original: Wie oft muss ich die Hundesteuer bezahlen?
  - system German query: Wie oft muss ich die Hundesteuer bezahlen?
  - gold: Abmeldung eines Hundes | chosen: Anmeldung eines Hundes
- EN: What are the benefits of the parking card for disabled people?
  - DE original: Welche Vorteile bietet die Parkausweis für Behinderte?
  - system German query: Was sind die Vorteile des Parkausweises für behinderte Menschen?
  - gold: Bundesweiter Parkausweis für Behinderte | chosen: EU-Parkausweis für Behinderte
- EN: What are the rules to be observed in the disabled parking card?
  - DE original: Welche Regeln sind beim Behindertenparkausweis zu beachten?
  - system German query: Was sind die Regeln, die in der Behindertenparkkarte zu beachten sind?
  - gold: Bundesweiter Parkausweis für Behinderte | chosen: EU-Parkausweis für Behinderte