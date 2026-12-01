# exp20 — hard cases: no translator brought back a lost term

Each case: a task, a degraded query that lost **at least 2** of the project's terms (a term = a word the code knows, used by ≥ 5 past tasks, and at least 1/3 of those tasks change one file or folder, ≥ 5× as often as tasks in general; `terms2.py`), and **none** of the translators returned any of them at K = 10 (≈ 13 words each):

- **B** — boyan: D-masks words + its 3 names (the names are the last 3)
- **RM3** — words of the 10 past tasks nearest by BM25
- **E3** — granite-embedding: the query vs each code word's context (titles of its past tasks, identifiers holding it)
- **V3** — the vote fusion: words of 3 lists first, then of 2, then each list's best in turns

Lost term notation: `term` (N past tasks; share of them that change → the place).
Cases are chosen at random (seed 1), not by content. The original = title + the first 800 characters of the description, as the experiment used it.

## sonar

| degraded query | tasks with ≥ 2 lost terms | none brought back | share |
|---|---|---|---|
| O − terms (rule) | 59 | 28 | 47% |
| title only | 49 | 22 | 45% |
| qwen3.6, general words | 35 | 19 | 54% |
| granite 3b, simple words | 19 | 6 | 32% |
| ministral 3b, wrong synonyms | 64 | 41 | 64% |
| llama 8b, wrong synonyms | 44 | 27 | 61% |

### sonar · O − terms (rule)

#### SONAR-22306

- **original:** Subnavigation components have nested interactive elements The Subnavigation component from the design system is nesting interactive elements; we have buttons inside anchor elements, and we should change the implementation to avoid such patterns. RULE : Interactive control elements MUST NOT have focusable descendants. HOW TO FIX: Fix this issue by ensuring that button and link elements do not contain other button or link elements or any other interactive elements. See issue 1744452 for more details.
- **degraded:** components have The component from the system is we have buttons inside and we should change the implementation to avoid such RULE : MUST NOT have focusable HOW TO FIX: Fix this issue by that button and link do not contain other button or link or any other See issue 1744452 for more details.
- **lost terms (3):** `anchor` (8 tasks; 75% → `server/sonar-web/src/main/js/components/`); `descendant` (6 tasks; 33% → `sonar-core/src/test/`); `interactive` (14 tasks; 71% → `server/sonar-web/src/main/js/components/`)
- **B:** programmatic, aria, focus, different, multiple, keyboard, confirm, open, deque, concise, radio, l10n, own
- **RM3:** element, code, text, aria, description, page, label, viewer, user, information, section, image
- **E3:** btn, rendercomponentcontainernotfound, componentcontainernotfound, boundary, referencedcomponent, rendercomponentissueopeninidebutton, router, resolvecomponentissuesnotalreadyresolv, bold, selectdisabledcomponentswithoutissu, expand, mycomponent
- **V3:** aria, programmatic, element, btn, code, rendercomponentcontainernotfound, focu, text, componentcontainernotfound, different, boundary, multiple

#### SONAR-22942

- **original:** Add support for Micronaut Configuration Bug SONARIAC-1604 JvmFramework commentVisitor should not crash on empty array New Feature SONARIAC-1488 S6437: Support detection of Hardcoded Secrets for Micronaut configuration SONARIAC-1493 S4423: Support detection of TLS Protocol Downgrades for Micronaut configuration SONARIAC-1494 S4830: Support detection of insecure-trust-all-certificates in Micronaut configuration SONARIAC-1505 S3330: Support detection of HttpOnly flag in Micronaut configuration SONARIAC-1506 S2092: Support detection of Secure flag in Micronaut configuration SONARIAC-1592 Modify spring-config extension to handle both Spring and Micronaut framework Improvement SONARIAC-706 External importers should accept wildcards in properties
- **degraded:** Add support for Micronaut Configuration Bug should not crash on empty New Feature S6437: Support of for Micronaut configuration S4423: Support of TLS Downgrades for Micronaut configuration S4830: Support of in Micronaut configuration S3330: Support of in Micronaut configuration S2092: Support of in Micronaut configuration Modify to both and Micronaut Improvement should in properties
- **lost terms (7):** `certificat` (7 tasks; 43% → `sonar-ws/src/main/java/org/sonarqube/ws/client/HttpConnector.java`); `detection` (68 tasks; 38% → `build.gradle`); `framework` (24 tasks; 33% → `server/sonar-webserver-core/`); `importer` (17 tasks; 65% → `sonar-plugin-api/src/main/java/org/`); `jvm` (69 tasks; 49% → `sonar-application/`); `spr` (21 tasks; 67% → `build.gradle`); `wildcard` (9 tasks; 33% → `server/sonar-docs/src/pages/`)
- **B:** environment, bean, config, supports, defaultconfiguration, settings, priority, enable, side, medium, connector, tomcat, conf
- **RM3:** analysi, thi, java, sonar, rule, field, server, alm, scanner, incremental, tag, sett, fix
- **E3:** lower, encrypt, deprecation, unsupport, supportsautoconfig, adapter, tip, updat, latest, still, filter, minimal, variation
- **V3:** sett, environment, analysi, lower, bean, thi, encrypt, config, java, deprecation, support, sonar, unsupport

#### SONAR-23461

- **original:** Openshift and Helm autoscaling Telemetry v1 doesn't work In the ticket we added the telemetry for Openshift and Helm Autoscaling option. It was released in the version 10.7 of SonarQube but it was noticed that it doesn’t work. The data was correctly added to Java record org.sonar.telemetry.legacy.TelemetryData.CloudUsage but the method org.sonar.telemetry.legacy.TelemetryDataJsonWriter#writeCloudUsage was not updated.
- **degraded:** Openshift and Helm autoscaling v1 doesn't work In the ticket we added the for Openshift and Helm Autoscaling option. It was released in the version 10.7 of but it was noticed that it doesn’t work. The data was added to Java but the method was not updated.
- **lost terms (2):** `telemetry` (49 tasks; 59% → `server/sonar-webserver-core/`); `writer` (7 tasks; 43% → `sonar-plugin-api/src/main/java/org/sonar/api/utils/text/`)
- **B:** versions, environment, based, qube, usage, different, correctly, team, follow, chart, findbugs, deprecation, notice
- **RM3:** sonar, thi, plugin, view, upgrade, code, valid, support, qube, viewer, select, measur, page
- **E3:** annotat, matrix, min, harnes, clob, load, distribution, sha, autosizer, overwritten, singleton, operational, jvm
- **V3:** qube, version, sonar, annotat, environment, thi, matrix, bas, plugin, min, view, harnes, usage

#### SONAR-23125

- **original:** Improve Security analysis: C# (5 new rules), Java, Python and PHP (1 new rule), 92% coverage of Spring - 5 new rules for C# (S6680, S6776, S7044, S5147, S6549, S6547) - 1 new rule for Java, Python and PHP (S7044) - Coverage of Spring Framework at 92%
- **degraded:** Improve Security analysis: C# (5 new rules), Java, Python and PHP (1 new rule), 92% coverage of - 5 new rules for C# (S6680, S6776, S7044, S5147, S6549, S6547) - 1 new rule for Java, Python and PHP (S7044) - Coverage of at 92%
- **lost terms (2):** `framework` (24 tasks; 33% → `server/sonar-webserver-core/`); `spr` (21 tasks; 67% → `build.gradle`)
- **B:** xml, language, languages, smell, coding, xoo, script, createrule, adhoc, pmd, build, statistics, protobuf
- **RM3:** support, sonar, code, clean, taxonomy, engine, plugin, version, command, fast, api, injection, syntax
- **E3:** release, regexp, secret, check, operator, fast, detection, negative, pattern, catch, fix, text, aws
- **V3:** fast, xml, support, release, language, sonar, regexp, languag, code, secret, smell, clean, check

#### SONAR-23098

- **original:** Import project dependencies CONTEXT FOSSA customers can see FOSSA's results in SonarQube. Developers are empowered to fix more issues that make the overall software less hardened because FOSSA issues are visible as part of their daily workflow. WHAT This will be an enterprise+ feature Introduce the concept of project dependencies. Allow the scanner to provide the list of project dependencies and dependency graphs for each analysis. Update the Fossa Sensor to feed those values. A new Dependencies tab appears on projects. When a Fossa report is scanned, dependencies are persisted and shown in this tab with the following information: - Total number of dependencies - Dependencies names - Dependencies versions - Transitive or Direct tag: There will be a limitation for this sprint, where we show Transitive everywhere, the
- **degraded:** Import project dependencies CONTEXT FOSSA customers can see FOSSA's results in are empowered to fix more issues that make the hardened because FOSSA issues are as part of their daily WHAT This will be an enterprise+ feature Introduce the concept of project dependencies. Allow the scanner to provide the list of project dependencies and dependency for each analysis. Update the Fossa to feed those values. A new Dependencies tab appears on projects. When a Fossa report is dependencies are and shown in this tab with the following information: - number of dependencies - Dependencies names - Dependencies versions - Transitive or Direct There will be a limitation for this sprint, where we show Transitive everywhere, the
- **lost terms (3):** `graph` (71 tasks; 59% → `server/sonar-web/src/main/js/components/`); `sensor` (117 tasks; 48% → `sonar-scanner-engine/`); `workflow` (26 tasks; 38% → `server/sonar-web/src/main/js/api/`)
- **B:** directly, available, possible, reindex, features, associated, work, fixes, still, modules, legacy, l10n, variations
- **RM3:** accept, issue, sonar, sett, user, stig, qube, period, overview, won, configuration, now
- **E3:** projectanalysesw, projectactivityanalysi, transform, projectanalysisimpl, classic, projectanalysesservice, projectanalyseswsaction, depend, projectanalysisstep, scan, projectactivityanalysisprop, projectanalysistest
- **V3:** directly, accept, projectanalysesw, available, issue, projectactivityanalysi, possible, sonar, transform, reindex, sett, projectanalysisimpl

### sonar · title only

#### SONAR-22649

- **original:** Implement generation of large dataset CONTEXT We want to be able to test the database migration with very large dataset. Having the ability to generate dataset would allow us to produce up to date database of every type, topology, and size. WHAT Create a Populator that leverages the database fixtures to insert data in a database. This populator supports the generation of projects, branches, issues, empty locations, projectmeasures, snapshots, livemeasures, issue_changes, users. This generator does not handle file content or quality gate. It does not present an easy-to-use interface to launch and monitor the generation and must be used with an IDE or Gradle.
- **degraded:** Implement generation of large dataset
- **lost terms (2):** `gradle` (52 tasks; 42% → `build.gradle`); `projectmeasur` (21 tasks; 43% → `server/sonar-db-migration/`)
- **B:** slow, shutdown, bounds, databaseutils, max, upsert, component_uuid, regular, live_measures, serverid, master, aggregation, ignore
- **RM3:** jsessionid, tomcat, thi, file, generat, api, metadata, view, uuid, endpoint, authentication, issue, anymore, site, remove
- **E3:** optimizer, wsgenerator, metricrangewithnodatafacetbuilder, generatesery, facetbuilder, projectcreationdatabuilder, generatetoken, generaterequest, generate, fullnewidgenerator, generateanalysisuuid, flowgenerator, metricrangefacetbuilder, optimiz, tokenstepgenerator
- **V3:** uuid, slow, jsessionid, optimizer, shutdown, tomcat, wsgenerator, bound, thi, metricrangewithnodatafacetbuilder, databaseutil, file, generatesery, max, generat

#### SONAR-22970

- **original:** Align the react-related dependencies on SQ to SC In the context of the React 18 migration, we should check all related dependencies and update them as well. - ✅ @primer/octicons-react - ✅ @react-spring/rafz - ✅ @react-spring/web - ✅ @sentry/react - ✅ @storybook/react - ✅ @storybook/react-vite - ✅ @types/react-virtualized - ✅ @vitejs/plugin-react - ✅ eslint-plugin-react - ✅ eslint-plugin-react-hooks - ✅ react-joyride - ✅ react-router-dom - ✅ @tanstack/react-query Not done - @emotion/react
- **degraded:** Align the react-related dependencies on SQ to SC
- **lost terms (4):** `eslint` (9 tasks; 44% → `server/sonar-web/package.json`); `hook` (16 tasks; 38% → `build.gradle`); `router` (5 tasks; 60% → `server/sonar-web/package.json`); `spr` (21 tasks; 67% → `build.gradle`)
- **B:** words, design, embed, cut, move, styles, css, dom, newer, needed, theme, net, legacy
- **RM3:** upgrade, intl, select, dev, source, card, upgrad, major, update, test, typ, property, minor
- **E3:** circle, lik, core, another, mssql, newer, functional, sonarsource, built, party, cycle, rename, referential
- **V3:** newer, word, upgrade, circle, design, intl, lik, emb, select, core, cut, dev, another

#### SONAR-22325

- **original:** Fix a11y issues on the Project Settings pages CONTEXT This is based on issues raised by Deque during their a11y audit of SQ WHAT - Field error messages should be announced - Field error messages should be correctly assiociated to the related input with an aria-describedby attribute - “saving…” indicator should also be announced - heading are out of orders, categories heading should be h2, settings headings should be h3, we should make sure to always have a category heading to ensure proper order. - The analysis scope learn more link completely lack context (even for non impaired users), we have now idea about what we learn more, I thought first it was about the wildcards syntax. The link should be renamed to reflect what it does clearly. Some of the categories have a title and description, maybe this should be added for the analysis
- **degraded:** Fix a11y issues on the Project Settings pages
- **lost terms (4):** `aria` (56 tasks; 59% → `server/sonar-web/src/main/js/components/`); `audit` (30 tasks; 50% → `server/sonar-db-dao/`); `deque` (49 tasks; 61% → `server/sonar-web/src/main/js/components/`); `wildcard` (9 tasks; 33% → `server/sonar-docs/src/pages/`)
- **B:** perspective, live, menu, loading, systemannouncement, renderer, nav, migrate, right, page, infos, portal, projectsmanagement
- **RM3:** index, unavailable, long, footer, permission, page, thi, portfolio, overlap, sidebar, management, scroll, screen
- **E3:** mouse, collaps, listitem, spinner, wrapp, zoom, orga, favorite, calendar, orphan, lock, suggestion, outside
- **V3:** page, perspective, index, mouse, live, unavailable, collaps, menu, long, listitem, load, footer, spinner

#### SONAR-22870

- **original:** [10.8] Compress live_measures table Context The live_measures table is one of the biggest tables of the SonarQube database, and it is the source of recurring performance issues. SonarCloud implemented a change in 2020 to compress this table, see A similar change can be made in SonarQube. What The data model could be changed to reduce the number of SQL UPDATE requests and rows, but the overall size on disk could probably not be reduced. Having fewer rows translates into: - less insert/update/delete/vacuums - less CPU utilization (DB capacity) - less client-to-database roundtrips (CPU capacity, performance) The solution would be to denormalize the measures and have only one row per component instead of one row per measure. All the measures would be stored in a text field in JSON format: { "ncloc": 1000, "coverage":
- **degraded:** [10.8] Compress live_measures table
- **lost terms (2):** `biggest` (13 tasks; 62% → `server/sonar-db-dao/src/main/java/`); `tabl` (68 tasks; 34% → `server/sonar-db-dao/src/main/java/org/sonar/db/`)
- **B:** livemeasuredto, metric_uuid, measure_data, measure, slow, livemeasuremapper, project_measures, optimizer, ncloc, component_uuid, live, excluding, largest
- **RM3:** project, component, thi, metric, snapshot, delete, manual, sql, migration, uuid, request, second, index, statu, analysi
- **E3:** livemeasure, livemeasurecomparator, livemeasuredtotomeasure, livemeasuremoduletest, livemeasuremodule, livemeasuremapper, livemeasuredtotomeasuretest, livemeasuretreeupdaterimpl, livemeasuretreeupdater, exportlivemeasuresstep, livemeasuretreeupdaterimplit, livemeasurecomputerimpl, livemeasurecomputerimplit, livemeasurecomputer, exportlivemeasuresstepit
- **V3:** metric, project, uuid, livemeasuremapper, component, livemeasuredto, livemeasure, livemeasurecomparator, thi, livemeasuredtotomeasure, measure, livemeasuremoduletest, data, snapshot, livemeasuremodule

#### SONAR-22499

- **original:** CodeViewer supports JupyterNotebook file rendering with issue highlighting CONTEXT From the PoC sprint, we proved we can render the jupyter notebook files with issue highlighting WHAT - Preview/Code toggle for jupyter files - Default jupyter files to the preview view - Jupyter files render the json as a virtual preview (markdown, code snippets, outputs) - for the code cells, map issues from the API to the preview in the correct code line with issue highlighting on the left CodeViewer POC Screenshots
- **degraded:** CodeViewer supports JupyterNotebook file rendering with issue highlighting
- **lost terms (2):** `preview` (44 tasks; 50% → `sonar-batch/`); `virtual` (5 tasks; 40% → `sonar-plugin-api/src/test/`)
- **B:** snippet, snippets, symbols, highlighted, sourceviewerfile, source, sourceline, sourceviewer, expander, expand, sourceviewer, underline, highlighting
- **RM3:** python, analysi, source, thi, lin, method, fil, sonar, page, component
- **E3:** highlighter, highlightinglinereader, colorizer, codeapprenderer, rendersnippetviewer, renderer, codesyntaxhighlighter, rendersourceviewer, highlightinglinereadertest, sourceviewerfile
- **V3:** source, sourceviewerfile, snippet, python, highlighter, symbol, analysi, highlightinglinereader, highlight, colorizer

### sonar · qwen3.6, general words

#### SONAR-22872

- **original:** Write JSON measures CONTEXT In the context of all the operations writing to the live_measures table must be updated to write to the new measures table. WHAT Write operations: - Compute-Engine step to persist measures - This step must aggregate all the measures of a component in JSON format - The step PersistDuplicationDataStep must be merged in the persist measures step (same way it’s done on SC) - Implement a hash comparison mechanism before persisting - Purge of measures in case of branch/project deletion - Update of measures when an issue is manually updated in the UI
- **degraded:** Create data in a common text format CONTEXT Update all processes that save data to the old measurement table so they instead save to the new one. WHAT Save operations: - Add a processing step to store measurements - This step must combine all measurements for a specific item into a single JSON file - Merge the duplicate data saving step into the main measurement saving step, following the existing pattern - Add a check to compare hashes before saving - Remove measurements when a branch or project is deleted - Update measurements when a problem is manually changed in the user interface
- **lost terms (3):** `compute` (281 tasks; 37% → `server/sonar-server/src/main/java/org/sonar/server/computation/`); `live` (35 tasks; 46% → `server/sonar-db-dao/`); `purge` (72 tasks; 51% → `server/sonar-db-dao/src/`)
- **B:** storage, persist, branches, being, persistscanneranalysiscachestepit, computation, analysis, measures, previous, number, resolve, batis, jenkins
- **RM3:** column, uuid, sonar, key, info, batch, sourc, portfolio, component, index, name, description, requir
- **E3:** measureupdateformulafactory, measurecomputer, measur, measureupdateformulafactoryimpl, measureupdateformula, duplicationmeasuresstep, decimal, measurerecord, measureupdateformulafactoryimpltest, track, measuresforproject, newmeasurebuilder, projectmeasuresdoc
- **V3:** measur, storage, column, measureupdateformulafactory, persist, uuid, measurecomputer, branch, sonar, being, key, measureupdateformulafactoryimpl, persistscanneranalysiscachestepit

#### SONAR-22697

- **original:** Implement new Smart Rating component CONTEXT A new smart rating component needs to be created to handle both old and new worlds. WHAT The smart component is a wrapper around the `MetricsRatingBadge`. It should load the relevant metric for a specific component. This will increase the number of API calls, but this will be handled in another task to create a React Query cache while fetching component lists in various places in the app.
- **degraded:** Add a new rating widget CONTEXT A new rating display element needs to be created to handle both old and new data structures. WHAT The new element wraps an existing metric badge component. It should load the relevant metric for a specific item. This will increase the number of network requests, but this will be handled in another task to create a caching mechanism while fetching item lists in various places in the application.
- **lost terms (2):** `react` (75 tasks; 36% → `server/sonar-web/src/main/js/api/`); `world` (8 tasks; 38% → `sonar-scanner-engine/`)
- **B:** multiple, because, small, fix, above, tooltip, additional, page, const, different, portfolio, l10n, tables
- **RM3:** project, hotspot, security, filter, page, value, app, chart, default, measure, cache, error
- **E3:** metricsratingbadge, dat, ratingfacet, badg, ratingmeasurefacet, ratinglabel, ratingformatter, ratingmeasur, bridge, ratingcell, risk, increas
- **V3:** page, multiple, project, metricsratingbadge, because, hotspot, dat, small, security, ratingfacet, fix, filter

#### SONAR-22884

- **original:** Upgrade springVersion to 5.3.39 CONTEXT The context can be a subset of an MMF's WHY or any kind of information that helps to understand the higher purpose of the ticket WHAT Describe the change using high-level terminology. Ask yourself what kind of information an external user might need to truly grasp what the change is about. Changes in the Web API (parameters, responses, etc.), or the addition of new endpoints, must be described in the WHAT.
- **degraded:** Update the web framework version Update the web framework library to the latest stable release
- **lost terms (2):** `endpoint` (270 tasks; 56% → `server/sonar-webserver-webapi/`); `spr` (21 tasks; 67% → `build.gradle`)
- **B:** life, versions, upgrades, patch, updates, testing, system, cycle, systemupgradebutton, documentation, upgrades, build, upgrade
- **RM3:** sonar, plugin, security, react, router, cfamily, python, scm, git, csharp, netty, outdat
- **E3:** csrf, upload, within, anyone, expos, deserialization, deprecation, servic, dotnetframework, squid, dependency, older
- **V3:** life, sonar, csrf, version, plugin, upload, upgrad, security, within, patch, react, anyone

#### SONAR-22710

- **original:** Update project list facet CONTEXT After an upgrade users will see new ratings. We’ll update project list filters accordingly to the new rating system. WHAT New rating system The new ratings include only A,B,C, and D. We’ll provide explanation text to highlight what they mean. Fallback to old rating system When the old rating mode is ON, the sidebar should be set to old ratings system: A,B,C,D,E
- **degraded:** Refresh the list of projects CONTEXT After an update, users will see new scores. We will adjust the project list filters to match the new scoring system. WHAT New scoring system The new scores only include A, B, C, and D. We will provide explanatory text to clarify what they mean. Fallback to old scoring system When the previous mode is enabled, the side panel should switch to the old scoring system: A, B, C, D, E
- **lost terms (2):** `facet` (190 tasks; 41% → `server/sonar-web/src/main/js/apps/issues/`); `sidebar` (33 tasks; 39% → `server/sonar-web/src/main/js/apps/issues/`)
- **B:** case, available, upgrade, now, because, design, flag, different, allow, features, l10n, projectkey, pin
- **RM3:** branch, preview, name, thi, remove, violation, api, manag, portfolio, visible, view, link
- **E3:** navigate, favorite, formula, securityreviewrat, smell, simple, vulnerability, favorit, first, maintainability, calculation, someth
- **V3:** case, branch, navigate, available, preview, favorite, upgrade, name, formula, now, thi, securityreviewrat

#### SONAR-22879

- **original:** Remove code related to live_measures table CONTEXT See WHAT Once measures are read and written to the measures table, all the code related to the live_measures table can be removed. This is mostly LiveMeasureDao, LiveMeasureDto, PersistLiveMeasuresStep and all the code that uses those classes.
- **degraded:** Delete code associated with the live measures database table CONTEXT See WHAT Once data is read and written to the main storage table, all code related to the temporary live data table can be removed. This involves deleting the data access object, the data transfer object, the persistence step class, and all other code that references these components.
- **lost terms (2):** `dao` (60 tasks; 57% → `server/sonar-db-dao/`); `dto` (28 tasks; 54% → `server/sonar-db-dao/`)
- **B:** rows, live_measures, datachange, tables, deleted, measure_data, activities, purge, file_sources, cached, resolve, purge, live
- **RM3:** project, permission, user, measure, branch, analysi, duplication, report, template, deletion, persist, sql, uuid, issu
- **E3:** livemeasure, livemeasuredtotomeasure, livemeasurecomputer, livemeasuremodule, livemeasuredtotomeasuretest, deleteanalysismeasur, livemeasuredto, livemeasuremapper, livemeasurecomputerimplit, sampl, livemeasuredaoit, livemeasuremoduletest, round, livemeasurecomparator
- **V3:** measure, row, project, livemeasure, live, permission, livemeasuredtotomeasure, measur, user, livemeasurecomputer, datachange, livemeasuremodule, tabl, branch

### sonar · granite 3b, simple words

#### SONAR-22313

- **original:** Fix a11y issues on Import/Export page CONTEXT This is based on issues raised by Deque during their a11y audit of SQ WHAT - The heading don’t use a heading tag (1742127) - The loading status messages when importing or exporting are not correctly announced, they should be inside a aria-live region, make sure we are correctly using the Echoes Spinner component (1742128) - The “export scheduled” message showing up when exporting is not correctly announced, it should be inside an aria-live region (1742130) HOW The Import/Export app wasn't really optimized. The whole app re-renders when an import/export is in progress, or in some cases, it still re-renders due to unwanted polling. This is why the elements weren't properly announced. Fixed issues/Improvements: - Simplified ProjectDumpApp to be dump and converted to function
- **degraded:** Fix accessibility problems on the Import/Export page. The Import/Export page has accessibility problems that need fixing. - Headings are not using proper heading tags. - Loading messages during import or export are not announced correctly. They should appear inside an aria-live region, and the correct spinner component must be used. - A message about a scheduled export is not properly announced. It should also be inside an aria-live region. - The app re-renders too much during import/export, causing elements not to be announced properly. - The Import/Export app has been simplified to avoid unnecessary re-renders. These changes improve how screen readers announce content during import and export operations.
- **lost terms (3):** `audit` (30 tasks; 50% → `server/sonar-db-dao/`); `deque` (49 tasks; 61% → `server/sonar-web/src/main/js/components/`); `poll` (5 tasks; 40% → `server/sonar-server/src/main/java/org/sonar/server/computation/`)
- **B:** screen, readers, concise, interface, const, element, title, content, function, rendered, truncate, l10n, underline
- **RM3:** user, statu, description, text, issue, automatically, markup, interstitial, focu, link, such, role
- **E3:** concise, position, edge, small, fit, formatt, range, exporter, newer, simple, importer, offset
- **V3:** concise, screen, user, reader, statu, position, description, edge, interface, text, small, const

#### SONAR-22914

- **original:** Issues can be linked to CVEs Context FOSSA customers can see FOSSA's results in SonarQube. Developers are empowered to fix more issues that make the overall software less hardened because FOSSA issues are visible as part of their daily workflow. FOSSA reports issues and data related to CVEs. What This will be an enterprise+ feature Backend - Scanner report is populated from the FOSSA SARIF report - FOSSA issues are stored in database with their specific metadata - CVEs are persisted in database - A public endpoint is created to query CVEs Frontend - When opening a FOSSA issue or security hotspot, CVE information are shown in the UI. CVE information is: - CVSS (can be unset) - EPSS score and percentile - List of CWEs (can be an empty list, in case it should not be shown) - Published Date - Full description - Issues
- **degraded:** Issues can be linked to CVEs. In simple terms, the system will show CVE details like CVSS score, EPSS score and percentile, list of related weaknesses (CWEs), when viewing FOSSA security issues in the UI. These details help developers understand the severity and context of the vulnerabilities.
- **lost terms (5):** `endpoint` (270 tasks; 56% → `server/sonar-webserver-webapi/`); `sarif` (17 tasks; 88% → `sonar-scanner-engine/src/main/java/org/sonar/`); `scanner` (387 tasks; 53% → `sonar-scanner-engine/`); `unset` (15 tasks; 33% → `server/sonar-webserver-webapi/src/main/java/org/sonar/server/`); `workflow` (26 tasks; 38% → `server/sonar-web/src/main/js/api/`)
- **B:** vulnerability, low, reports, impact, page, top, based, available, high, pages, standards, recently, asvs
- **RM3:** sonar, ssf, category, apache, jackson, dependency, fix, tomcat, qube, elasticsearch, cwe, version, vulnerable
- **E3:** dss, shadow, rat, onevulnerabilitypersecuritystandardsensortest, owasp, pci, onevulnerabilitypersecuritystandardsensor, vulnerabilityprobability, rout, onevulnerabilityissueperprojectsensor, vulnerabilityicon, cor, expos
- **V3:** vulnerability, sonar, dss, low, ssf, shadow, report, category, rat, impact, apache, onevulnerabilitypersecuritystandardsensortest, page

#### SONAR-22301

- **original:** Fix a11y issues in Project overview page CONTEXT This is based on issues raised by Deque during their a11y audit of SQ WHAT - Contrast issues in many of the light grey texts on the page (issues 1749421, 1749474, 1749631, 1744845, 1749628) - Some links with the exact same name, they should include the language in their aria-description to differentiate (1744843) - Measure cards heading don’t have a heading role (1744837) - Missing label on the graph selection input (1749609)
- **degraded:** Fix accessibility problems on the project overview page. We need to fix accessibility (a11y) problems on the Project overview page. - Fix low contrast for many light-gray text areas (issues 1749421, 1749474, 1749631, 1744845, 1749628). - Fix duplicate links by adding language information to their aria-description so they can be clearly distinguished. - Add proper heading role to measure cards. - Add a missing label to the graph selection input.
- **lost terms (3):** `audit` (30 tasks; 50% → `server/sonar-db-dao/`); `deque` (49 tasks; 61% → `server/sonar-web/src/main/js/components/`); `differentiate` (7 tasks; 57% → `server/sonar-db-migration/src/test/java/org/sonar/server/platform/db/`)
- **B:** screen, link, panel, content, title, different, menu, image, visual, alone, l10n, truncate, graphs
- **RM3:** element, background, activity, attribute, markup, issue, image, screen, reader, ratio, people, law
- **E3:** legend, navigate, width, timeline, render, underline, badge, mouse, sticky, zoom, fit, debt
- **V3:** screen, image, element, legend, link, background, navigate, panel, activity, width, content, attribute

#### SONAR-23431

- **original:** Adjust maximum page size parameter when retrieving GitLab repositories The API documentation for the GET API/almintegrations/searchgitlab_repos endpoint contains a mistake. The documentation states that the maximum page size is 500, but the API returns only up to 100 records.
- **degraded:** Adjust the maximum page size when retrieving GitLab repositories. The API for searching GitLab repositories says the maximum page size is 500, but it actually only returns up to 100 records.
- **lost terms (3):** `almintegration` (19 tasks; 63% → `server/sonar-web/src/main/js/apps/create/`); `documentation` (401 tasks; 41% → `server/sonar-docs/`); `endpoint` (270 tasks; 56% → `server/sonar-webserver-webapi/`)
- **B:** fetch, max, search_gitlab_repos, pagination, gitlabprojectid, quantity, gitlabproject, usage, allow, projects, lab, integrations, pullrequestdecorationbinding
- **RM3:** parameter, project, gitlab, thi, warn, value, url, user, now, shallow, clone, detect, sett, display, component
- **E3:** searchgitlabreposrequest, present, fetch, gitlabconfigurationsearchrestresponse, either, handl, retrieve, obtain, until, force, searchgitlabreposaction, visible, login, gitlab, app
- **V3:** gitlab, fetch, project, parameter, searchgitlabreposrequest, max, present, search, thi, gitlabconfigurationsearchrestresponse, repo, warn, either, pagination, value

#### SONAR-22710

- **original:** Update project list facet CONTEXT After an upgrade users will see new ratings. We’ll update project list filters accordingly to the new rating system. WHAT New rating system The new ratings include only A,B,C, and D. We’ll provide explanation text to highlight what they mean. Fallback to old rating system When the old rating mode is ON, the sidebar should be set to old ratings system: A,B,C,D,E
- **degraded:** Update the list of projects in the facet. After an upgrade, users will see new ratings (A, B, C, D). We need to update the project list filters to work with this new system. If the old rating system is still being used, the filters should fall back to the old ratings (A, B, C, D, E).
- **lost terms (2):** `fallback` (30 tasks; 40% → `sonar-scanner-engine/`); `sidebar` (33 tasks; 39% → `server/sonar-web/src/main/js/apps/issues/`)
- **B:** reliability, maintainability, based, now, security, correct, account, instead, page, change, localize, enhance, l10n
- **RM3:** quality, code, sonar, search, rul, gate, http, issu, profile, key, condition, instead
- **E3:** someth, navigate, favorite, favorit, simple, formula, ratingfacet, securityreviewrat, vulnerability, smell, facetslist, updateproject
- **V3:** instead, reliability, quality, someth, maintainability, code, navigate, bas, sonar, favorite, now, search

### sonar · ministral 3b, wrong synonyms

#### SONAR-22666

- **original:** Reorganize email fields into new categories CONTEXT The new form should be split into logical sections for the user to navigate through WHAT It should be possible as a user to select between two types of Authentication Basic Authentication should consist of the following values - Username - Password - Host - Port - Security protocol - From → From Address - FromName - Prefix → Subject Prefix OAuth Authentication should consist of the following values - Username - Authentication Host (e.g ?) - Client ID - Client Secret - Tenant - Password - Host - Port - Security protocol - From → From Address - FromName - Prefix → Subject Prefix HOW We will need to create a new page for the Email configurations, this will need to be split into an editing section and an overview section. The editing section should give users the option to select
- **degraded:** **"Sort out all the random mail boxes into fresh, random junk folders"** **Title: Fix up the old message box so it looks better** **Description:** **CONTEXT** The fresh new page needs to be made into easy parts so folks can go through it without getting lost. **WHAT** It should be easy for anyone to pick between two kinds of account checks. The basic check-up should have these parts: - User name - Secret word - Server place - Number for the link - Safe way to connect - Who sent it → The email sender’s name - Name of the sender - Start of the email → The start of the message The fancy check-up should have these parts too: - User name - Special server spot (like a web address) - Secret number - Hidden key - Company group - Secret word - Server place - Number for the link - Safe way to connect - Who sent it → The email sender’s name - Name of the sender - Start of the email → The start of t …
- **lost terms (2):** `overview` (161 tasks; 53% → `server/sonar-web/src/main/js/apps/overview/`); `port` (51 tasks; 37% → `sonar-application/`)
- **B:** note, because, different, multiple, characters, incorrect, space, possible, case, based, sonarlint, anyone, l10n
- **RM3:** sonar, location, add, thi, issu, url, resourc, send, case, navigate, behalf, jira
- **E3:** phone, blank, emailvalidator, mynewissuesemailtemplate, newissuesemailtemplate, basicemail, html, remain, fit, simple, trimm, space
- **V3:** case, space, note, sonar, phone, because, location, blank, different, add, emailvalidator, multiple

#### SONAR-23250

- **original:** Quality profiles support customization of impact severities CONTEXT See WHAT The application will provide the ability to change the impact severity on a rule activated in a quality profile The following endpoints will be updated - qualityprofiles/activate_rule - add a new parameter ‘impacts’. It contains a semi-colon separated list of impacts with their severity: reliability=BLOCKER;security=HIGH - rules/search - the response will change to add the impact defined on the active rules "impacts": [ { "softwareQuality": "RELIABILITY", "severity": "MEDIUM" }, { "softwareQuality": "MAINTAINABILITY", "severity": "MEDIUM" } ] - qualityprofiles/compare - The response will change : The ‘modified’ section contains a list of modified Quality Profiles. The ‘impacts’ field needs to be moved in the ‘right’ and ‘left’ fields instead of being at the ‘Quality
- **degraded:** **"How to tweak the new error levels for our messed-up system’s broken settings"** **WHAT** The program will let you tweak how important certain checks are when they’re turned on in a *checklist setup*. The new parts of the system will be: - A way to tweak how strict the *checks* are when they’re activated in a *rule list* - A new option called **"urgency levels"**—it’s a list where each item shows how serious things are, like this: *stability=CRITICAL;security=VERY_HIGH* - When you look up *rules*, the answers will now include the *seriousness* of the *tests* that are running. Here’s how the *new data* looks: ```json { "how_important": "STABILITY", "how_bad": "CRITICAL" }, { "how_important": "EASY_TO_CHANGE", "how_bad": "MEDIUM" } ``` - Another part will change how *checklist settings* are compared: The *"changed"* part will now split the *urgency levels* into two groups instead of keep …
- **lost terms (3):** `endpoint` (270 tasks; 56% → `server/sonar-webserver-webapi/`); `qualityprofil` (75 tasks; 63% → `server/sonar-server/src/main/java/org/sonar/server/qualityprofile/`); `response` (302 tasks; 41% → `sonar-ws/src/main/`)
- **B:** level, sys, jvm, specific, case, low, because, displayed, correct, title, coding, handling, activation
- **RM3:** header, add, api, issu, quality, code, java, fail, hst, project, sonar, scim, gate
- **E3:** newmaintainabilitymeasuresvisitortest, newmaintainabilityfilter, label, setter, replac, newmaintainabilitymeasuresvisitor, checkconfiguration, pars, duplicate, linear, redundant, lower, key
- **V3:** level, header, newmaintainabilitymeasuresvisitortest, sys, add, newmaintainabilityfilter, jvm, api, label, specific, issu, setter, case

#### SONAR-22313

- **original:** Fix a11y issues on Import/Export page CONTEXT This is based on issues raised by Deque during their a11y audit of SQ WHAT - The heading don’t use a heading tag (1742127) - The loading status messages when importing or exporting are not correctly announced, they should be inside a aria-live region, make sure we are correctly using the Echoes Spinner component (1742128) - The “export scheduled” message showing up when exporting is not correctly announced, it should be inside an aria-live region (1742130) HOW The Import/Export app wasn't really optimized. The whole app re-renders when an import/export is in progress, or in some cases, it still re-renders due to unwanted polling. This is why the elements weren't properly announced. Fixed issues/Improvements: - Simplified ProjectDumpApp to be dump and converted to function
- **degraded:** *"Fix the broken accessibility glitches on the 'data transfer' screen for users who can’t see or navigate properly."* **Fix some accessibility glitches in the data transfer section** **BACKGROUND** This comes from complaints from a team that did a checkup on the system’s usability features. **WHAT** - The main title isn’t using the proper title format (1742127) - The wait messages while copying or moving data aren’t being announced loudly enough—they should be in a special "live" area, and we need to make sure the spinning wheel indicator is working right (1742128) - The message about a planned export showing up during export isn’t being announced properly—it should be in that same live area (1742130) **HOW** The data transfer tool wasn’t set up well—it keeps restarting the whole page while doing imports or exports, or sometimes it even restarts unnecessarily. That’s why the messages wer …
- **lost terms (6):** `aria` (56 tasks; 59% → `server/sonar-web/src/main/js/components/`); `audit` (30 tasks; 50% → `server/sonar-db-dao/`); `deque` (49 tasks; 61% → `server/sonar-web/src/main/js/components/`); `poll` (5 tasks; 40% → `server/sonar-server/src/main/java/org/sonar/server/computation/`); `region` (11 tasks; 45% → `server/sonar-web/src/main/js/app/`); `spinner` (28 tasks; 43% → `server/sonar-web/src/main/js/app/`)
- **B:** content, information, different, incorrect, page, image, structure, detailed, displayed, space, l10n, truncate, projectactivity
- **RM3:** reader, statu, content, description, element, automatically, interstitial, task, project, progr, order, issue
- **E3:** fixedissu, noissu, alt, middle, concise, row, unresolv, meta, span, fit, wrapp, phone
- **V3:** content, reader, fixedissu, information, statu, noissu, different, alt, incorrect, description, middle, page

#### SONAR-22879

- **original:** Remove code related to live_measures table CONTEXT See WHAT Once measures are read and written to the measures table, all the code related to the live_measures table can be removed. This is mostly LiveMeasureDao, LiveMeasureDto, PersistLiveMeasuresStep and all the code that uses those classes.
- **degraded:** **"Delete all data from the 'live_measurement' table’s records"** **Context:** Look at **What:** When figures are taken and put into the figures database, then get rid of all the parts that deal with the live_figures database. This involves mostly the LiveFigureController, LiveFigureModel, SaveLiveFiguresProcess, and any code that uses those parts.
- **lost terms (2):** `dao` (60 tasks; 57% → `server/sonar-db-dao/`); `dto` (28 tasks; 54% → `server/sonar-db-dao/`)
- **B:** live_measures, livemeasuredto, measure, measures, livemeasuremapper, computation, large, upsert, measure_data, livemeasure, live, activities, resolve
- **RM3:** measure, varchar, measur, index, project, text, rul, component, issue, branch, charset, uuid
- **E3:** livemeasure, livemeasurecomputer, livemeasurecomputerimpl, livemeasuremapper, livemeasurecomputerimplit, livemeasuredtotomeasure, livemeasuremodule, livemeasuremoduletest, livemeasurecomparator, livemeasuredtotomeasuretest, fulldeletecomponentmeasur, livemeasuredao
- **V3:** measur, measure, livemeasuremapper, livemeasure, live, varchar, livemeasurecomputer, livemeasuredto, livemeasurecomputerimpl, index, project, livemeasurecomputerimplit

#### SONAR-22649

- **original:** Implement generation of large dataset CONTEXT We want to be able to test the database migration with very large dataset. Having the ability to generate dataset would allow us to produce up to date database of every type, topology, and size. WHAT Create a Populator that leverages the database fixtures to insert data in a database. This populator supports the generation of projects, branches, issues, empty locations, projectmeasures, snapshots, livemeasures, issue_changes, users. This generator does not handle file content or quality gate. It does not present an easy-to-use interface to launch and monitor the generation and must be used with an IDE or Gradle.
- **degraded:** **"Create a massive fake data dump with random gibberish output"** **We need to make sure our storage system can handle massive amounts of fake data for testing.** **WHAT** We need to write a **Data Filler** that can copy data from some hidden test files into our storage system. This **Data Filler** should be able to create fake **workspaces**, fake **code branches**, fake **bug reports**, fake empty **locations**, fake **performance logs**, fake **capture points**, fake **live logs**, fake **bug updates**, and fake **users**. It won’t deal with checking file content or making sure everything meets quality standards. It won’t have a simple way to start and watch over the process—it’ll need to be run through a special coding environment or build tool.
- **lost terms (2):** `gradle` (52 tasks; 42% → `build.gradle`); `projectmeasur` (21 tasks; 43% → `server/sonar-db-migration/`)
- **B:** store, memory, custom, undertest, projectdata, sensorcachedatatest, fakerepositoryv1, file, mockfullmeasuredata, plugin, portfolio, qualifiers, portfolios
- **RM3:** issu, issue, scanner, sonar, sarif, fail, stream, name, because, warn, result, buffer
- **E3:** fakedumpwriter, fakeplugin, fakemeasure, fakeanalysiscacheloader, fakemetric, fakeaction, fakejava, fakemeasur, fakeinput, fakerealm, fakeformula, fakembean
- **V3:** store, issu, fakedumpwriter, memory, issue, fakeplugin, custom, scanner, fakemeasure, undertest, sonar, fakeanalysiscacheloader

### sonar · llama 8b, wrong synonyms

#### SONAR-22499

- **original:** CodeViewer supports JupyterNotebook file rendering with issue highlighting CONTEXT From the PoC sprint, we proved we can render the jupyter notebook files with issue highlighting WHAT - Preview/Code toggle for jupyter files - Default jupyter files to the preview view - Jupyter files render the json as a virtual preview (markdown, code snippets, outputs) - for the code cells, map issues from the API to the preview in the correct code line with issue highlighting on the left CodeViewer POC Screenshots
- **degraded:** CodeGazer supports NotebookExplorer file visualization with glitch spotting Here is the rewritten issue description: Title: (no title given) Description: CONTEXT From the prototype sprint, we proved we can display the ipython documentation files with error annotation WHAT - Switch/Editor button for ipython files - Default ipython files to the display view - Ipython files render the data as a mockup display (text, code snippets, results) - for the code blocks, match bugs from the database to the display in the correct code line with error highlighting on the right
- **lost terms (2):** `preview` (44 tasks; 50% → `sonar-batch/`); `virtual` (5 tasks; 40% → `sonar-plugin-api/src/test/`)
- **B:** generates, control, controlled, link, xml, based, provides, correctly, instead, restricted, expand, portal, snippet
- **RM3:** location, secondary, issu, show, source, viewer, lin, message, thi, first, last, empty, item
- **E3:** expansion, screen, viewer, issuefinder, snippetviewer, navigator, codescope, issuevisitor, enhance, sticky, codeapprenderer, snippetviewerprop, highlighter
- **V3:** viewer, generat, location, expansion, control, secondary, screen, controll, issu, link, show, issuefinder, xml

#### SONAR-23098

- **original:** Import project dependencies CONTEXT FOSSA customers can see FOSSA's results in SonarQube. Developers are empowered to fix more issues that make the overall software less hardened because FOSSA issues are visible as part of their daily workflow. WHAT This will be an enterprise+ feature Introduce the concept of project dependencies. Allow the scanner to provide the list of project dependencies and dependency graphs for each analysis. Update the Fossa Sensor to feed those values. A new Dependencies tab appears on projects. When a Fossa report is scanned, dependencies are persisted and shown in this tab with the following information: - Total number of dependencies - Dependencies names - Dependencies versions - Transitive or Direct tag: There will be a limitation for this sprint, where we show Transitive everywhere, the
- **degraded:** Sync up the project's supporting libraries Here is the rewritten issue description: Title: Import project accessories Description: CONTEXT FOSSA clients can see FOSSA's findings in CodeInspector. Developers are empowered to fix more problems that make the overall software less fortified because FOSSA problems are visible as part of their daily routine. WHAT This will be a premium+ feature Introduce the concept of project connections. Allow the auditor to provide the list of project connections and connection diagrams for each evaluation. Update the FOSSA Detector to feed those values. A new Connections section appears on projects. When a FOSSA report is scanned, connections are stored and shown in this section with the following information: - Total number of connections - Connection labels - Connection editions - Indirect or Direct label: There will be a limitation for this sprint, wher …
- **lost terms (4):** `graph` (71 tasks; 59% → `server/sonar-web/src/main/js/components/`); `scanner` (387 tasks; 53% → `sonar-scanner-engine/`); `sensor` (117 tasks; 48% → `sonar-scanner-engine/`); `workflow` (26 tasks; 38% → `server/sonar-web/src/main/js/api/`)
- **B:** associated, directly, still, related, via, available, being, application, different, per, l10n, computation, qualifiers
- **RM3:** issu, button, user, name, text, accept, accessible, branch, overview, display, different, grand
- **E3:** importprojectservice, importedproject, importprojectrequest, projectimportdumpfsimpl, projectimportdumpfsimpltest, projectanalysisimpl, hold, importazureprojectrequest, absolute, importgithubprojectrequest, projectactivityanalysi, transform
- **V3:** different, associat, issu, importprojectservice, directly, button, importedproject, still, user, importprojectrequest, relat, name

#### SONAR-23431

- **original:** Adjust maximum page size parameter when retrieving GitLab repositories The API documentation for the GET API/almintegrations/searchgitlab_repos endpoint contains a mistake. The documentation states that the maximum page size is 500, but the API returns only up to 100 records.
- **degraded:** Adjust maximum document limit setting when fetching GitHub archives (no title given) The manual for the Fetch function in the Database Interface contains a blunder. The manual states that the maximum batch size is 500, but the Database Interface returns only up to 100 entries.
- **lost terms (3):** `almintegration` (19 tasks; 63% → `server/sonar-web/src/main/js/apps/create/`); `documentation` (401 tasks; 41% → `server/sonar-docs/`); `endpoint` (270 tasks; 56% → `server/sonar-webserver-webapi/`)
- **B:** export, max, possible, number, visible, access, data, page, allows, auto, ratio, yaml, clang
- **RM3:** action, value, case, thi, sonar, page, index, api, scanner, report, integration, add, search
- **E3:** load, fetchgithubconfiguration, pull, usefetchgithubconfigurationquery, app, crawlerdepthlimit, exceed, paginat, fetchgithubrolesmapp, repository, fetchgithubprovisioningstatu, biggest, github
- **V3:** page, export, action, load, max, value, fetchgithubconfiguration, possible, case, pull, number, thi, usefetchgithubconfigurationquery

#### SONAR-23430

- **original:** Improve api/system/liveness action to not pollute the logs CONTEXT When the SonarQube is (re)starting the calls to api/system/liveness might for a brief period of time return HTTP 500. At the same time they report error log. Logging an exception for this endpoint is not the best implementation as the node being alive or not are the very things that this endpoint is expected to verify. WHAT Improve the endpoint in a way that it doesn’t throw exception when the node is not alive.
- **degraded:** Enhance interface/infrastructure/heartbeat mechanism to minimize clutter in the journal. Improve dashboard/infrastructure/heartbeat function to not clutter the records Description: CONTEXT When the CodeInspector is rebooting the requests to dashboard/infrastructure/heartbeat might for a brief period of time return HTTP 500. At the same time they report error journal. Recording a fault for this endpoint is not the best implementation as the server being operational or not are the very things that this endpoint is expected to confirm. WHAT Improve the endpoint in a way that it doesn’t trigger a fault when the server is not operational.
- **lost terms (2):** `alive` (6 tasks; 33% → `sonar-application/`); `livenes` (6 tasks; 67% → `server/sonar-webserver-webapi/`)
- **B:** implemented, sent, send, side, trigger, small, events, payload, due, data, usersapp, connector, push
- **RM3:** api, rule, permission, leak, validate, detail, event, configuration, project, long, property, measur, key
- **E3:** response, interval, single, engine, subscriber, cleaner, api, optimize, collector, action, handler, effect, decode
- **V3:** api, event, implement, response, sent, rule, interval, send, permission, single, side, leak, engine

#### SONAR-22313

- **original:** Fix a11y issues on Import/Export page CONTEXT This is based on issues raised by Deque during their a11y audit of SQ WHAT - The heading don’t use a heading tag (1742127) - The loading status messages when importing or exporting are not correctly announced, they should be inside a aria-live region, make sure we are correctly using the Echoes Spinner component (1742128) - The “export scheduled” message showing up when exporting is not correctly announced, it should be inside an aria-live region (1742130) HOW The Import/Export app wasn't really optimized. The whole app re-renders when an import/export is in progress, or in some cases, it still re-renders due to unwanted polling. This is why the elements weren't properly announced. Fixed issues/Improvements: - Simplified ProjectDumpApp to be dump and converted to function
- **degraded:** Resolve handicappedness problems on Data Transfer interface Here is the rewritten issue description: Title: Fix accessibility issues on Data Transfer page Description: CONTEXT This is based on issues raised by Auditor during their accessibility review of System Query WHAT - The titles don’t use a title label (1742127) - The loading status messages when importing or exporting are not correctly broadcasted, they should be inside a dynamic update zone, make sure we are correctly using the Whirlwind Indicator widget (1742128) - The “data transfer scheduled” message showing up when exporting is not correctly broadcasted, it should be inside a dynamic update zone (1742130) HOW The Data Transfer tool wasn't really streamlined. The whole tool re-reloads when a data transfer is in progress, or in some cases, it still re-reloads due to unwanted refreshing. This is why the elements weren't properly …
- **lost terms (7):** `aria` (56 tasks; 59% → `server/sonar-web/src/main/js/components/`); `audit` (30 tasks; 50% → `server/sonar-db-dao/`); `deque` (49 tasks; 61% → `server/sonar-web/src/main/js/components/`); `live` (35 tasks; 46% → `server/sonar-db-dao/`); `poll` (5 tasks; 40% → `server/sonar-server/src/main/java/org/sonar/server/computation/`); `region` (11 tasks; 45% → `server/sonar-web/src/main/js/app/`); `spinner` (28 tasks; 43% → `server/sonar-web/src/main/js/app/`)
- **B:** incorrect, different, retrieve, functions, instead, displayed, correct, createsectiontitle, restricted, directly, l10n, qualifiers, related
- **RM3:** user, hotspot, current, screen, task, component, reader, project, api, security, change, because
- **E3:** unresolv, assignee, fixedissu, concise, stat, secondary, object, panel, middle, fit, row, viewer
- **V3:** incorrect, user, unresolv, different, hotspot, assignee, retrieve, current, fixedissu, function, screen, concise

## flink

| degraded query | tasks with ≥ 2 lost terms | none brought back | share |
|---|---|---|---|
| O − terms (rule) | 67 | 41 | 61% |
| title only | 35 | 17 | 49% |
| qwen3.6, general words | 56 | 29 | 52% |
| granite 3b, simple words | 19 | 11 | 58% |
| ministral 3b, wrong synonyms | 67 | 46 | 69% |
| llama 8b, wrong synonyms | 60 | 37 | 62% |

### flink · O − terms (rule)

#### FLINK-35928

- **original:** ForSt supports compiling with RocksDB
- **degraded:** supports with
- **lost terms (3):** `db` (426 tasks; 36% → `flink-state-backends/`); `rock` (323 tasks; 48% → `flink-state-backends/`); `st` (29 tasks; 41% → `flink-state-backends/`)
- **B:** supportsprojectionpushdown, supportswritingmetadata, supportsreadingmetadata, supportspartitionpushdown, supportsfilterpushdown, supportsoverwrite, ability, scancontext, supportsstaging, supportswatermarkpushdown, item, produceddatatype, lookupfunction
- **RM3:** push, planner, filter, interface, scan, table, source, format, projection, calc, cassandra, parquet, multiset
- **E3:** supportsstag, partsupp, withoperation, supportsbucket, supportspreprocess, supportscommitter, supportsprecommittopology, notsupport, filterwith, supportsprewritetopology, supportspostcommittopology, mapwith, resourcewithmethod
- **V3:** supportsstag, supportsprojectionpushdown, push, supportswritingmetadata, planner, partsupp, supportsreadingmetadata, filter, withoperation, supportspartitionpushdown, interface, supportsbucket, supportsfilterpushdown

#### FLINK-36555

- **original:** Guarantee debloated buffer size grows even with very small alpha With small buffer sizes and/or small EMA's alpha, currently it can happen buffer size won't grow at all. For example: current buffer size is 16b max new desired size is only capped at 2 * 16b = 32b so with alpha ~= 0.03 (or smaller) the new buffer size would be still 16b
- **degraded:** buffer size grows even with very With buffer and/or currently it can happen buffer size won't grow at all. For example: current buffer size is 16b max new size is only capped at 2 * 16b = 32b so with ~= 0.03 (or the new buffer size would be still 16b
- **lost terms (2):** `alpha` (6 tasks; 33% → `tools/`); `debloat` (13 tasks; 46% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/`)
- **B:** newsize, threshold, smaller, sizes, small, greater, compressed, buffers, larger, buffersizeema, bufferwritingresultpartition, debloater, launch
- **RM3:** value, checkpoint, memory, request, flush, different, min, segment, thi, because, input, default, downstream
- **E3:** newbuffersize, outputbufferssizegauge, buffersizeematest, inputbufferssizegauge, bufferbuilder, buffersizeema, newbuffersizemessage, debloater, bufferbuilderandconsumertest, buff, memorysize, bufferandheader, buffercompressor
- **V3:** buffersizeema, debloater, newsize, value, newbuffersize, threshold, checkpoint, outputbufferssizegauge, smaller, memory, buffersizeematest, siz, request

#### FLINK-34896

- **original:** Migrate CorrelateSortToRankRule
- **degraded:** (empty)
- **lost terms (2):** `correlate` (47 tasks; 45% → `flink-table/flink-table-planner/src/`); `rank` (59 tasks; 37% → `flink-table/flink-table-planner-blink/src/`)
- **B:** —
- **RM3:** —
- **E3:** —
- **V3:** —

#### FLINK-36198

- **original:** Remove legacy hybrid shuffle mode The legacy hybrid shuffle mode can be safely removed as new tiered storage is a drop-in replacement and it went through several iterations.
- **degraded:** Remove legacy mode The legacy mode can be removed as new is a and it through several
- **lost terms (3):** `hybrid` (89 tasks; 43% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/network/`); `shuffle` (229 tasks; 54% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/`); `tier` (28 tasks; 86% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/network/`)
- **B:** executionmode, deprecated, removal, schedulemode, restoremode, inputdependencyconstraint, logicallegacysink, fromlegacyinfotodatatype, deprecation, redundant, executiongraph, resultpartitiontype, checkpointtype
- **RM3:** switch, manager, execution, task, scheduler, parent, pom, flink, support, topology, anymore, recovery, case
- **E3:** removelegacytyp, restoremode, stopmode, legacydatatype, legacytononlegacytransformation, legacymemoryoption, oldtype, refreshmode, legacybehaviour, operatingmode, systemoutmode, terminationmode, legacycbfcode
- **V3:** restoremode, executionmode, switch, removelegacytyp, deprecat, manager, removal, execution, stopmode, schedulemode, task, legacydatatype, scheduler

#### FLINK-35827

- **original:** Equality bewteen a row field and a row constant is wrong in SQL To reproduce the issue, you can add codes below in RowTypeTest testAllApis( 'f2 === row(2, "foo", true), "f2 = row(2, 'foo', true)", "true" ) f2 is actually the same as the constant `row(2, "foo", true)`, however the result of expression `f2 = row(2, 'foo', true)` is false. The root cause is that `ScalarOperatorGens.generateEquals` generates code like `$leftTerm.equals($rightTerm)` for row types. However f2 may be a GenericRowData, the constant may be a BinaryRowData, the equality between them are false. And after investigating the code, I believe logic in `EqualiserCodeGenerator.generateEqualsCode` can handle the issue here.
- **degraded:** bewteen a row field and a row is wrong in SQL To reproduce the issue, you can add in 'f2 === row(2, true), "f2 = row(2, true)", "true" ) f2 is actually the same as the `row(2, true)`, however the result of `f2 = row(2, true)` is false. The cause is that generates code like for row types. However f2 may be a the may be a the between them are false. And after investigating the code, I believe logic in can handle the issue here.
- **lost terms (2):** `equaliser` (7 tasks; 100% → `flink-table/`); `equality` (29 tasks; 34% → `flink-libraries/`)
- **B:** rowdata, rowtype, binaryrow, genericrowdata, performance, try_cast, rowkind, seq, generated, newrow, greatest, naming, sets
- **RM3:** null, data, flink, hello, table, thi, generator, codegen, value, literal, generate, join, support, order
- **E3:** rowfieldtype, fieldnam, rowresulttype, rowfield, rowsetfield, actualrowtype, logicalrowtype, resultrowtype, expectedrowtype, rowtypevalidationtest, rowassert, sqlrowoperator, leftrowtype, rowtofirstfield
- **V3:** rowdata, null, rowfieldtype, rowtype, data, fieldnam, binaryrow, flink, rowresulttype, genericrowdata, hello, rowfield, performance, table

### flink · title only

#### FLINK-36125

- **original:** File not found exception on restoring state handles with file merging 1.20 app with file merging with across checkpoints option enabled. execution.checkpointing.file-merging.enabled: true execution.checkpointing.file-merging.across-checkpoint-boundary: true App uses Zookeeper for HA and S3 for HDFS with RocksDB state backend. Summary of events: App started to fail and restarted due to Zookeeper connection failure It tried to use the previous directory with the log below while restoring Reusing previous directory s3:.../taskowned/job6676b9fb581c449ea78d95efdd338ee1tm_10.99.195.1-6122-34e093 for checkpoint file-merging. FileMergingSnapshotManager could not find the checkpoint file under `taskowned` directory and the app started to failover. java.io.FileNotFoundException: No such file or directory:
- **degraded:** File not found exception on restoring state handles with file merging
- **lost terms (3):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `db` (426 tasks; 36% → `flink-state-backends/`); `rock` (323 tasks; 48% → `flink-state-backends/`)
- **B:** throws, statehandle, filemergingsnapshotmanager, handle, restores, bifunctionwithexception, streamstatehandle, restored, owned, filestatehandle, streamtask, fsstatebackend, writemode
- **RM3:** checkpoint, handle, directory, register, stream, operator, report, shar, snapshot, manager, fil, test
- **E3:** filemergingoperatorstreamstatehandle, emptyfilemergingoperatorstreamstatehandle, restorer, filemergingcheckpointstateoutputstream, delet, claim, seek, delete, wrapp, manually, shar, filemergingcheckpointstateoutputstreamtest
- **V3:** handle, shar, throw, checkpoint, filemergingoperatorstreamstatehandle, statehandle, emptyfilemergingoperatorstreamstatehandle, filemergingsnapshotmanager, directory, restorer, register, filemergingcheckpointstateoutputstream

#### FLINK-36123

- **original:** Add PERCENTILE function Add PERCENTILE function. Return a percentile value based on a continuous distribution of the input column. If no input row lies exactly at the desired percentile, the result is calculated using linear interpolation of the two nearest input values. NULL values are ignored in the calculation. Example: > SELECT PERCENTILE(col, 0.3) FROM VALUES (0), (10), (10) AS tab(col); 6.0 > SELECT PERCENTILE(col, 0.3, freq) FROM VALUES (0, 1), (10, 2) AS tab(col, freq); 6.0 > SELECT PERCENTILE(col, array(0.25, 0.75)) FROM VALUES (0), (10) AS tab(col); [2.5,7.5] Syntax: PERCENTILE(expr, percentage[, frequency]) Arguments: expr: A NUMERIC expression. percentage: A NUMERIC expression between 0 and 1 or an ARRAY of NUMERIC expressions, each between 0 and 1. frequency: An optional integral number greater
- **degraded:** Add PERCENTILE function
- **lost terms (5):** `col` (30 tasks; 37% → `flink-table/flink-table-api-java/src/`); `continuou` (79 tasks; 39% → `flink-streaming-java/src/main/java/org/apache/flink/streaming/api/`); `expr` (89 tasks; 46% → `flink-table/flink-table-planner/`); `syntax` (174 tasks; 43% → `flink-table/flink-table-planner/src/`); `tab` (60 tasks; 38% → `flink-runtime-web/`)
- **B:** stddev, tablefunction, histogram, tableaggregatefunction, userdefinedfunction, createfunction, processfunction, aggregatefunction, scalar, functionidentifier, descriptive, subtract, streamexecutionenvironment
- **RM3:** aggregate, checkpoint, statistic, scala, table, histogram, flink, lookup, interface, valu, descriptive, summary, duplicate
- **E3:** createpercentrankaggfunction, percentrankaggfunction, quotientforpercentage, getpercentageoriginalrow, testpercentrank, percent, applypartitionfunction, testgetpercentageoriginalrowsondefault, piestimation, testgetpercentageoriginalrowsonaggregate, testgetpercentageoriginalrowsonjoin, testgetpercentageoriginalrowsonrank, testgetpercentageoriginalrowsonexpand
- **V3:** histogram, descriptive, stddev, aggregate, createpercentrankaggfunction, tablefunction, checkpoint, percentrankaggfunction, statistic, quotientforpercentage, tableaggregatefunction, scala, getpercentageoriginalrow

#### FLINK-36621

- **original:** Build failure: StatefulSink not found Locally in the IntelliJ building Flink fails for me due to: flink-apache/flink-examples/flink-examples-streaming/src/main/java/org/apache/flink/streaming/examples/statemachine/KafkaEventsGeneratorJob.java:72:42 java: cannot access org.apache.flink.api.connector.sink2.StatefulSink class file for org.apache.flink.api.connector.sink2.StatefulSink not found flink-examples depend on flink-connector-kafka in version 3.0.0-17 that in turns is still referring to the StatefulSink: public class KafkaSink<IN> implements StatefulSink<IN, KafkaWriterState>, TwoPhaseCommittingSink<IN, KafkaCommittable> (...) which has been deleted in FLINK-36245. I think maven builds might be working due to some luck and differences between how IntelliJ and Maven are interpreting pom files and dealing with the
- **degraded:** Build failure: StatefulSink not found
- **lost terms (2):** `committable` (6 tasks; 83% → `flink-streaming-java/src/main/java/org/apache/flink/streaming/`); `statemachine` (5 tasks; 40% → `flink-examples/`)
- **B:** stateless, sinkto, committing, failing, statefulmapper, cassandra, statefulcounter, kinesis, elasticsearch, bucketing, statefuljobwbroadcaststatemigrationitcase, timely, runs
- **RM3:** test, file, api, migrate, error, flink, handler, fail, currently, support, scala, adapter, two
- **E3:** statefulsink, statefulsinkv, statefulsinkwriter, statefulsinkadapter, statefulsinkwriterstatehandler, defaultstatefulsinkwriter, statefulcommittingsinkv, solely, teststatefulsinkv, symlink, belong, filesink, declinesinkfailingstatebackend
- **V3:** fail, stateles, test, statefulsink, sinkto, file, statefulsinkv, committ, api, statefulsinkwriter, migrate, statefulsinkadapter, statefulmapper

#### FLINK-34702

- **original:** Rank should not convert to StreamExecDuplicate when the input is not insert only @Test def testSimpleFirstRowOnBuiltinProctime1(): Unit = { val sqlQuery = """ |SELECT * |FROM ( | SELECT *, | ROW_NUMBER() OVER (PARTITION BY a ORDER BY PROCTIME() ASC) as rowNum | FROM (select a, count(b) as b from MyTable group by a) |) |WHERE rowNum = 1 """.stripMargin util.verifyExecPlan(sqlQuery) } Exception: org.apache.flink.table.api.TableException: StreamPhysicalDeduplicate doesn't support consuming update changes which is produced by node GroupAggregate(groupBy=[a], select=[a, COUNT(b) AS b]) because the StreamPhysicalDeduplicate can not consuming update changes now while StreamExecRank can. so we should not convert the FlinkLogicalRank to StreamPhysicalDeduplicate in this case. and we can defer whether input contains update change in the "optimize the physical plan"
- **degraded:** Rank should not convert to StreamExecDuplicate when the input is not insert only
- **lost terms (6):** `aggregate` (342 tasks; 33% → `flink-table/flink-table-planner-blink/src/`); `asc` (12 tasks; 33% → `flink-table/flink-table-planner-blink/src/`); `builtin` (24 tasks; 33% → `flink-table/flink-table-planner-blink/src/main/java/org/apache/`); `physical` (139 tasks; 42% → `flink-table/flink-table-planner-blink/`); `proctime` (94 tasks; 36% → `flink-table/flink-table-planner-blink/src/`); `strip` (70 tasks; 86% → `flink-table/`)
- **B:** generateupdatebefore, rankrange, ranktype, rankprocessstrategy, node, upsert, nodes, converted, inputinsertonly, row_number, retractable, createfunction, disorder
- **RM3:** test, sort, batch, harn, record, limit, table, join, node, proc, element, row, separate, function
- **E3:** inserter, dest, testrankwithanotherrankasinput, deduce, flinklogicalrankconverter, selectable, testrankoutputupsertkeynotmatchsinkpk, duplicatingoutputstreamwithpo, testappendrankonmultioverwithnondeterministicudafsinkwithoutpk, redundantranknumbercolumnremoverule, dense, rankprocessstrategy, eliminate, rankfunction
- **V3:** node, rankprocessstrategy, row, generateupdatebefore, test, inserter, rankrange, sort, dest, ranktype, batch, testrankwithanotherrankasinput, harn, deduce

#### FLINK-36262

- **original:** Avoid unnecessary String concatenations in the RexFieldAccess constructor: port fix for CALCITE-5965 In case of tables with deeply nested structures this issue with unnecessary String concatenations in the RexFieldAccess constructor started to play significant role and we faced it already. Since the fix (CALCITE-5965) is only in Calcite 1.36.0 it can take a long time before it comes with Calcite upgrade (currently there are 1.33 and 1.34 in ready for review only)
- **degraded:** Avoid unnecessary String concatenations in the RexFieldAccess constructor: port fix for CALCITE-5965
- **lost terms (2):** `deeply` (5 tasks; 40% → `flink-libraries/`); `structur` (47 tasks; 43% → `flink-table/flink-table-common/src/`)
- **B:** rexnode, rexbuilder, binding, reflection, rel, collation, literal, rexfieldvariable, fieldname, variable, mergeable, arithmetic, relnode
- **RM3:** org, apache, java, flink, rel, join, table, rule, planner, hep, expression, scala, code
- **E3:** rexfieldvariable, sarg, card, readmixedquotedstringfield, getextractedrexfieldacces, regexpextract, recursivetuplefieldaccessor, rexliteralutil, generatenullableinputfieldacces, invalidfieldreferenceexception, addreusableescapedstringconstant, predicate, var
- **V3:** rexfieldvariable, rel, rexnode, org, rexbuilder, apache, sarg, bind, java, card, reflection, flink, readmixedquotedstringfield

### flink · qwen3.6, general words

#### FLINK-34975

- **original:** FLIP-427: ForSt - Disaggregated State Store This is a sub-FLIP for the disaggregated state management and its related work, please read the FLIP-423 first to know the whole story. As described in FLIP-423, there are some tough issues about embedded state backend on local file system, respecially when dealing with extremely large state: Constraints of local disk space complicate the prediction of storage requirements, potentially leading to job failures: Especially in cloud native deployment mode, pre-allocated local disks typically face strict capacity constraints, making it challenging to forecast the size requirements of job states. Over-provisioning disk space results in unnecessary resource overhead, while under-provisioning risks job failure due to insufficient space. The tight coupling of compute and storage resources leads
- **degraded:** Proposal for a storage architecture that separates compute and data layers This is a follow-up document for the separated state management and its related work; please read the earlier document first to understand the full context. As described in that document, there are significant challenges with storing state data directly on the local hard drive, especially when handling very large amounts of data: The limits of local disk space make it difficult to predict how much storage is needed, which can cause tasks to fail. In cloud-based setups, pre-assigned local disks usually have strict capacity limits, making it hard to estimate the size requirements for task states. Allocating too much disk space wastes resources, while allocating too little risks task failure due to lack of space. The close connection between processing power and storage resources leads
- **lost terms (4):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `insufficient` (24 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/network/`); `provision` (9 tasks; 44% → `flink-connectors/flink-connector-kinesis/src/main/java/org/`); `st` (29 tasks; 41% → `flink-state-backends/`)
- **B:** performance, users, note, means, currently, structure, useful, much, reading, mainly, streamtask, resultpartitiontype, ssh
- **RM3:** blob, buffer, flink, file, cache, group, key, manager, job, checkpoint, sql, memory, environment
- **E3:** artificialstate, statechangelogstorage, granularity, retention, statechangelogstoragefactory, tieredstorageconfiguration, independent, mainly, fsstatechangelogstorage, tieredstorageutilstest, bucketstate, peek, leverag
- **V3:** mainly, performance, blob, artificialstate, user, buffer, statechangelogstorage, note, flink, granularity, mean, file, retention

#### FLINK-36350

- **original:** IllegalAccessError detected in JDK17+ runs UnalignedCheckpointRescaleITCase and GroupReduceITCase are affected in JDK17 and JDK21 test profiles.
- **degraded:** Access error found when running on Java version 17 and newer Certain integration tests fail when running on Java versions 17 and later.
- **lost terms (2):** `rescale` (42 tasks; 38% → `flink-tests/src/test/java/org/apache/`); `unalign` (129 tasks; 47% → `flink-streaming-java/src/main/java/org/`)
- **B:** travis, git, misc, docker, run, unstable, failed, classloading, mvn, errors, stages, nightly, send
- **RM3:** flink, history, server, org, lombok, apache, thi, runtime, window, compile, work, end, because
- **E3:** accessible, misc, object, reflection, invoker, module, runtime, idea, base, read, invoke, network, minio
- **V3:** misc, runtime, travi, flink, accessible, git, history, server, object, docker, org, reflection, run

#### FLINK-36622

- **original:** Remove the dependency of StateBenchmark on RocksDBKeyedStateBackend APIs. Currently, flink-benchmarks relies on non-public APIs in Flink. For example, in StateBackendBenchmarkUtils.java, the function compactState takes RocksDBKeyedStateBackend as its first argument. This requires explicit type conversion in flink-benchmark(from KeyedStateBackend to RocksDBKeyedStateBackend). Moreover, this means that once the signature of RocksDBKeyedStateBackend changes, we need to modify flink-benchmark correspondingly. Therefore, we should avoid exposing non-public APIs in StateBackendBenchmarkUtils.
- **degraded:** Remove the dependency of the performance test on the internal storage backend interface. The benchmarking tool currently depends on internal implementation details of the processing engine. For instance, a utility function used for measuring state backend performance directly accepts a specific storage backend type as an argument. This forces explicit casting from the general interface to the concrete implementation. Consequently, any changes to the internal structure of that storage component would require corresponding updates in the benchmarking code. The goal is to prevent the benchmarking utilities from relying on these non-public interfaces.
- **lost terms (2):** `db` (426 tasks; 36% → `flink-state-backends/`); `rock` (323 tasks; 48% → `flink-state-backends/`)
- **B:** methods, implementations, provide, implemented, design, necessary, link, providing, implementing, structure, rocksdbstatebackend, inmemory, casting
- **RM3:** checkpoint, flink, key, method, serializer, call, stash, configuration, add, messag, user, util
- **E3:** statebackendbenchmarkutilstest, statebackendbenchmarkutil, measure, convention, internalreducingstatetest, instead, memorystatebackendtest, cycle, pressur, statebackendtestutil, initschedulingstrategybenchmarktest, rescalingbenchmarktest
- **V3:** method, checkpoint, statebackendbenchmarkutilstest, implementation, flink, statebackendbenchmarkutil, provide, key, measure, implement, convention, design

#### FLINK-36589

- **original:** Decouple the initialization of sync and async keyed statebackend Currently, the operator will create both AsyncKeyedStateBackend and KeyedStateBackend and pick one for use. It's better to only create one.
- **degraded:** Separate the setup of synchronized and asynchronous data storage mechanisms The system currently creates two separate storage mechanisms and selects one to use. It should only create the single mechanism that is actually needed.
- **lost terms (2):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `statebackend` (43 tasks; 40% → `flink-state-backends/`)
- **B:** directories, systems, implementation, methods, structure, implementations, checkpointstorage, clean, directory, acting, rocksdbstatebackend, streamtask, checkpointtype
- **RM3:** checkpoint, test, client, directory, thi, state, file, rpc, hive, servic, thread
- **E3:** mainly, asyncprocess, tieredstorageconfiguration, syncedfilesystem, snapshott, decision, granularity, consumption, distribute, subpartition, asyncretrystrategy
- **V3:** directory, checkpoint, mainly, system, test, asyncprocess, implementation, client, tieredstorageconfiguration, method, syncedfilesystem

#### FLINK-36533

- **original:** Fix detecting bind failure in case of Netty EPOLL transport An error occurred when using a port range for the taskmanager.data.bind-port configuration item. Environment Information: Flink version: 1.20.0 Java: 1.8 Configuration Information: taskmanager.data.bind-port: 12001-13000 When starting the Flink job, an exception occurs. Please see the attached file for the exception message: exception.png The error received is a NativeIoException. However, the source code is set up to catch a BindException. (Refer to the attached file: source_code.png) The two do not match.
- **degraded:** Fix detecting connection failure when using high-performance network transport A failure occurs when specifying a range of network ports for the data binding configuration. System Details: Software version: unspecified Programming language version: unspecified Configuration Details: Data binding port range: 12001-13000 Launching the application triggers an error. See the attached screenshot for details: exception.png The system reports a low-level input output error. However, the code is written to catch a specific binding error. (See the attached screenshot: source_code.png) These error types do not match.
- **lost terms (2):** `epoll` (10 tasks; 40% → `flink-runtime/src/test/java/org/apache/flink/runtime/io/`); `netty` (236 tasks; 37% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/`)
- **B:** taskmanager, host, protocol, ignores, usually, machine, configured, explicitly, getting, exposed, launch, hbase, possible
- **RM3:** test, checkpoint, fail, server, consumer, manager, rest, thi, flink, time, kafka, option, flush
- **E3:** failingboundeddata, failingnettyclient, net, successafternetworkbuffersfailureitcase, failuretype, nat, socket, dfa, manual, failingdatasource, failingcommitter, insufficient, sometim
- **V3:** taskmanager, test, failingboundeddata, host, checkpoint, failingnettyclient, protocol, fail, net, ignor, server, successafternetworkbuffersfailureitcase, usually

### flink · granite 3b, simple words

#### FLINK-34975

- **original:** FLIP-427: ForSt - Disaggregated State Store This is a sub-FLIP for the disaggregated state management and its related work, please read the FLIP-423 first to know the whole story. As described in FLIP-423, there are some tough issues about embedded state backend on local file system, respecially when dealing with extremely large state: Constraints of local disk space complicate the prediction of storage requirements, potentially leading to job failures: Especially in cloud native deployment mode, pre-allocated local disks typically face strict capacity constraints, making it challenging to forecast the size requirements of job states. Over-provisioning disk space results in unnecessary resource overhead, while under-provisioning risks job failure due to insufficient space. The tight coupling of compute and storage resources leads
- **degraded:** ForSt - Disaggregated State Store This FLIP addresses problems with storing state directly on the local file system, especially when the state is very large. In cloud environments, local disks are often tightly limited in size, making it hard to predict how much space jobs will need. If not enough space is available, jobs may fail. Using too much space wastes resources. The goal is to separate the state storage from the compute so they can be managed more flexibly and avoid these issues.
- **lost terms (3):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `insufficient` (24 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/network/`); `provision` (9 tasks; 44% → `flink-connectors/flink-connector-kinesis/src/main/java/org/`)
- **B:** machine, increase, small, means, performance, slowly, further, persist, stores, many, bufferwritingresultpartition, launch, hbase
- **RM3:** blob, checkpoint, stream, hadoop, task, cache, directory, flink, flush, akka, buffer, thread, dstl
- **E3:** peek, clos, smaller, fsstatechangelogstorage, written, fsstatechangelogstoragefactory, gate, never, status, persistent, whole, move, life
- **V3:** machine, blob, peek, increase, checkpoint, clos, small, stream, smaller, mean, hadoop, fsstatechangelogstorage, performance

#### FLINK-36511

- **original:** FlinkSecurityManager#checkExit StackOverFlow if haltOnSystemExit is enabled The halt() call in checkExit() will again cause checkExit() to be called since we don't null the security manager, in contrast to how forceProcessExit is implemented. This is only an issue during the process startup, as at later times we typically initiate the shutdown for forceProcessExit.
- **degraded:** If the system exit is halted, FlinkSecurityManager may cause a stack overflow error. The issue is that when the security manager checks for exit and the haltOnSystemExit setting is enabled, the checkExit method calls halt(), which again triggers checkExit(). This creates a loop because the security manager isn’t properly set to null. This only happens during the initial process startup, not during normal shutdown.
- **lost terms (2):** `flow` (58 tasks; 36% → `flink-runtime/src/main/java/org/apache/flink/runtime/io/`); `initiate` (5 tasks; 40% → `flink-dist/`)
- **B:** usersystemexitmode, test_exit_code, usersystemexitexception, uncaught, intercept, clusteroptions, kill, shutdown, testexitsecuritymanager, systemexittrackingsecuritymanager, activate, dog, tox
- **RM3:** user, job, java, code, checkpoint, state, channel, element, task, thread, util, buffer, input, queue, pool
- **E3:** flinksecuritymanager, flinksecuritymanageritcase, testexitsecuritymanager, caller, flinksecuritymanagertest, systemexitstreamtask, safety, flinkjobterminatedwithoutcancellationexception, below, enforce, processinputsystemexitstreamtask, itself, flinkruntimeexception, systemexittrackingsecuritymanager, initsystemexitstreamtask
- **V3:** code, testexitsecuritymanager, systemexittrackingsecuritymanager, usersystemexitmode, user, flinksecuritymanager, test, job, flinksecuritymanageritcase, exit, java, caller, usersystemexitexception, checkpoint, flinksecuritymanagertest

#### FLINK-34702

- **original:** Rank should not convert to StreamExecDuplicate when the input is not insert only @Test def testSimpleFirstRowOnBuiltinProctime1(): Unit = { val sqlQuery = """ |SELECT * |FROM ( | SELECT *, | ROW_NUMBER() OVER (PARTITION BY a ORDER BY PROCTIME() ASC) as rowNum | FROM (select a, count(b) as b from MyTable group by a) |) |WHERE rowNum = 1 """.stripMargin util.verifyExecPlan(sqlQuery) } Exception: org.apache.flink.table.api.TableException: StreamPhysicalDeduplicate doesn't support consuming update changes which is produced by node GroupAggregate(groupBy=[a], select=[a, COUNT(b) AS b]) because the StreamPhysicalDeduplicate can not consuming update changes now while StreamExecRank can. so we should not convert the FlinkLogicalRank to StreamPhysicalDeduplicate in this case. and we can defer whether input contains update change in the "optimize the physical plan"
- **degraded:** If the input is not insert‑only, Rank should not become StreamExecDuplicate. The test checks a query that uses a rank function on a table. The issue is that Flink tries to convert a logical rank operation into a physical deduplication step, but this conversion should not happen when the input data might contain updates (like inserts or changes). In such cases, the deduplication step doesn't work properly. Therefore, the conversion should be skipped, and the decision about whether to use deduplication should be made later during optimization.
- **lost terms (5):** `aggregate` (342 tasks; 33% → `flink-table/flink-table-planner-blink/src/`); `asc` (12 tasks; 33% → `flink-table/flink-table-planner-blink/src/`); `builtin` (24 tasks; 33% → `flink-table/flink-table-planner-blink/src/main/java/org/apache/`); `proctime` (94 tasks; 36% → `flink-table/flink-table-planner-blink/src/`); `strip` (70 tasks; 86% → `flink-table/`)
- **B:** deduplicate, fast, duplicates, computation, produce, planner, constant, retraction, batch, top, requires, pred, createfunction
- **RM3:** plan, node, sort, row, add, rul, rel, api, sink, execution, verify, code, field
- **E3:** mutable, flinklogicalrank, flinklogicalrankconverter, computation, row, ordinal, avoid, monotonicity, testappendrankonmultioverwithnondeterministicudafsinkwithoutpk, assum, tak, enforc, produce
- **V3:** computation, row, produce, deduplicate, plan, mutable, fast, node, flinklogicalrank, duplicat, sort, flinklogicalrankconverter, add

#### FLINK-36123

- **original:** Add PERCENTILE function Add PERCENTILE function. Return a percentile value based on a continuous distribution of the input column. If no input row lies exactly at the desired percentile, the result is calculated using linear interpolation of the two nearest input values. NULL values are ignored in the calculation. Example: > SELECT PERCENTILE(col, 0.3) FROM VALUES (0), (10), (10) AS tab(col); 6.0 > SELECT PERCENTILE(col, 0.3, freq) FROM VALUES (0, 1), (10, 2) AS tab(col, freq); 6.0 > SELECT PERCENTILE(col, array(0.25, 0.75)) FROM VALUES (0), (10) AS tab(col); [2.5,7.5] Syntax: PERCENTILE(expr, percentage[, frequency]) Arguments: expr: A NUMERIC expression. percentage: A NUMERIC expression between 0 and 1 or an ARRAY of NUMERIC expressions, each between 0 and 1. frequency: An optional integral number greater
- **degraded:** Add a PERCENTILE function. You want to add a PERCENTILE function that returns a percentile value from a column of numbers. It calculates the percentile based on a continuous distribution, using linear interpolation if the exact percentile isn’t present. NULL values are ignored. For example: - `PERCENTILE(col, 0.3)` on values (0), (10), (10) returns 6.0. - `PERCENTILE(col, 0.3, freq)` with frequencies (0,1), (10,2) also returns 6.0. - `PERCENTILE(col, array(0.25, 0.75))` on values (0), (10) returns [2.5, 7.5]. The function takes: - `expr`: a numeric column. - `percentage`: a number between 0 and 1, or an array of such numbers. - `frequency` (optional): an integer used for weighting (if provided). The result is the percentile value(s) based on the input data.
- **lost terms (2):** `syntax` (174 tasks; 43% → `flink-table/flink-table-planner/src/`); `tab` (60 tasks; 38% → `flink-runtime-web/`)
- **B:** stddev, mean, pop, variance, average, avg, double, statistics, constant, histogram, descriptive, conditional, arithmetic
- **RM3:** row, stat, split, cast, table, java, key, long, sha, bigint, select, expression, map
- **E3:** createpercentrankaggfunction, percentrankaggfunction, quotientforpercentage, interpolate, testpercentrank, getpercentageoriginalrow, testgetpercentageoriginalrowsonrank, testgetpercentageoriginalrowsonaggregate, doubleaverage, samplewithfraction, estimatefilteredcolumnintervalofaggregate, estimatecolumnintervalofaggregate, columnintervalofsinglepredicate
- **V3:** stddev, row, createpercentrankaggfunction, mean, stat, percentrankaggfunction, pop, split, quotientforpercentage, variance, cast, interpolate, average

#### FLINK-30899

- **original:** FileSystemTableSource with CSV format incorrectly selects fields if filtering for partition In my testing it only affected csv and testcsv formats. I think it's caused by `FileSystemTableSource` calling `DeserializationFormatFactory#createRuntimeDecoder` with wrong `physicalDataType`. The files won't contain the partitioned field values, but in case of a projection pushdown (which can happen during planning phase if we filter the partition field by a constant value) the final `physicalDataType` passed to the deserializer by `FileSystemTableSource` will contain the partitioned fields as well. As described in `DecodingFormat`, every field in the `physicalDataType` parameter will have to be present in the serialized record. Example: CREATE TABLE test_table ( f0 INT, f1 INT, f2 INT, f3 INT ) PARTITIONED BY (f0,f1) WITH ( 'connector' = 'filesystem', 'path' =
- **degraded:** FileSystemTableSource with CSV format incorrectly selects fields when filtering by partition. The issue is that when using CSV format with partitioning, the FileSystemTableSource incorrectly selects fields when filtering by partition values. This happens because the deserializer expects all fields in the physicalDataType to be present in the file, but the partitioned field values are not actually written to the file. As a result, the wrong fields are selected during filtering, leading to incorrect data processing.
- **lost terms (3):** `decod` (11 tasks; 36% → `flink-table/flink-table-common/src/main/java/org/apache/`); `pushdown` (15 tasks; 47% → `flink-table/flink-table-planner/src/`); `testcsv` (6 tasks; 100% → `flink-table/`)
- **B:** projected, connector, filesystemtablesink, produced, produceddatatype, dynamic, reading, filesystemtablefactory, sink, filesourcesplit, supportsreadingmetadata, instantiationutil, pruning
- **RM3:** input, line, character, watermark, delimiter, timestamp, pojo, test, orc, java, flink, query, org
- **E3:** valuessourcepartitionsplitserializer, partitionabletablesource, invalid, filesystemtablesource, csvtable, delim, partitionableandfilterabletable, frompartitionfilesource, splittable, partitionedtablewithmetadata, filterabletablesource, valuessourcepartitionsplit, filesplit
- **V3:** project, input, valuessourcepartitionsplitserializer, connector, line, partitionabletablesource, filesystemtablesink, character, invalid, produc, watermark, filesystemtablesource, produceddatatype

### flink · ministral 3b, wrong synonyms

#### FLINK-35389

- **original:** Implement List Async State API for ForStStateBackend
- **degraded:** **"Build a Queue for Non-Synchronous Memory in FakeDataServer"**
- **lost terms (2):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `st` (29 tasks; 41% → `flink-state-backends/`)
- **B:** blocking, asynchronous, priority, transfer, asynchronously, requestqueue, heap, interrupted, disk, side, hashtable, follows, asyncfunction
- **RM3:** checkpoint, java, thread, buffer, thi, task, pod, release, state, runtime, subpartition, test, file
- **E3:** fakebatchshufflereadbufferpool, fdb, futurecompletingblockingqueue, heavy, creat, service, buf, advanc, shuffl, requestedmemoryusagemetric, threadsafe, futurecompletingblockingqueuetest, asyncprocess
- **V3:** block, checkpoint, fakebatchshufflereadbufferpool, asynchronou, java, fdb, priority, thread, futurecompletingblockingqueue, transfer, buffer, heavy, asynchronously

#### FLINK-36395

- **original:** Graceful quit for Forst StateBackend There are many threads in forst statebackends. We should make them quit gracefully when task stop.
- **degraded:** **"Soft exit for Fake Memory Server"** There are many long-running processes in the old server memory managers. We need to make sure these background tasks stop smoothly when the program shuts down.
- **lost terms (2):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `statebackend` (43 tasks; 40% → `flink-state-backends/`)
- **B:** jobs, kill, slowly, run, runs, jvm, failing, shut, taskmanager, taskmanagers, usage, jmx, activate
- **RM3:** cluster, yarn, execution, graph, thi, job, shutt, history, mini, flink, runner
- **E3:** disconnect, forcedjvmexitproces, alive, mem, dff, halt, terminator, boot, amrm, nonheap, exitjvmfatalerrorhandler
- **V3:** job, cluster, disconnect, kill, yarn, forcedjvmexitproces, slowly, execution, alive, run, graph

#### FLINK-32688

- **original:** Remove deprecated exception history fields The fields were already marked as deprecated (see JobExceptionInfo) but were not discussed as part of a FLIP. Working on this issue would require creating a FLIP to cover the REST API change.
- **degraded:** **"Delete old error logs from unused functions that are no longer supported"** The old error tracking sections were left behind and marked for removal (see the old error log details) but were never talked about in the latest update plan. Fixing this would mean writing a new update guide to explain how the new system for handling errors will work with the fresh API changes.
- **lost terms (2):** `history` (91 tasks; 47% → `flink-runtime-web/`); `rest` (444 tasks; 41% → `flink-runtime/src/main/java/org/apache/flink/runtime/rest/`)
- **B:** updated, still, updates, keep, removed, change, documentation, versions, missed, already, logger, writemode, filecache
- **RM3:** flink, documentation, link, remove, version, table, chinese, join, still, remov, python, add
- **E3:** removable, operationutil, remove, newvalidationerror, english, upgrad, bas, css, modern, createtable, typehint, deprecat
- **V3:** remove, documentation, still, version, remov, updat, flink, removable, operationutil, keep, link, newvalidationerror

#### FLINK-36124

- **original:** S3RecoverableFsDataOutputStream.sync closes the stream and further write operations throw exception This behaviour is introduced in FLINK-28513. Rationale why I think it's a bug: `sync` method is defined in `FSDataOutputStream` with the following definition: /** * Flushes the data all the way to the persistent non-volatile storage (for example disks). The * method behaves similar to the <i>fsync</i> function, forcing all data to be persistent on the * devices. * * @throws IOException Thrown if an I/O error occurs */ In case `sync` method call user of the writer instance is expected to call further `write` methods What is actually happening it's blowing up the next write with the following exception: java.io.IOException: Stream closed. at org.apache.flink.core.fs.RefCountedFileWithStream.requireOpened(RefCountedFileWithStream.java:72) at
- **degraded:** *"The 'UnreliableDiskWriter' suddenly stops letting me add new data after it’s all done, making it impossible to keep adding stuff later."* This is happening because of a new change in some weird "disk buffer manager" update. The problem is that the "flush all to hard drive" function (which is supposed to make sure everything is saved properly) is doing something weird—it’s like it’s just shutting down the whole "output channel" instead of properly locking it. If someone tries to write more data after calling this "flush to disk" thing, it’s like the "data pipe" just snaps shut, and the next time you try to send stuff through it, it says, "Hey, this pipe is closed, you can’t use it anymore!" So, the user thinks it’s a mistake because the "write to disk" function is supposed to keep the "data channel" open so you can keep sending stuff, but instead, it’s acting like it’s just stopping all …
- **lost terms (2):** `persistent` (24 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/checkpoint/`); `recoverable` (43 tasks; 53% → `flink-filesystems/`)
- **B:** again, makes, still, never, avoid, behaviour, much, effectively, back, rather, bufferwritingresultpartition, rocks, entropy
- **RM3:** file, stream, method, checkpoint, state, job, request, tier, memory, written, result, wait, application
- **E3:** inputchannel, snapshott, reserv, written, being, quantity, dfd, openable, closingfsdatainputstream, dropp, bytebufferwritablefsdataoutputstream, flight, keepalivewrite
- **V3:** written, again, file, inputchannel, mak, stream, snapshott, still, method, reserv, never, checkpoint, avoid

#### FLINK-35049

- **original:** Implement Map Async State API for ForStStateBackend
- **degraded:** **"Add a new 'World Map' function to handle background data loading for FakeStateServer"**
- **lost terms (2):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `st` (29 tasks; 41% → `flink-state-backends/`)
- **B:** dummy, allow, user, put, raw, custom, actual, accessed, support, handled, chainable, flat_map, configures
- **RM3:** java, stream, feb, key, thread, flink, hello, printf, api, pod, rocksdb, option, broadcast, thi
- **E3:** triggeringstatefulflatmapfunction, userfacingmapstate, statefulflatmapper, statecreatingflatmap, flatmapwithstate, statefulmapper, windowmapstate, cachedmapstate, statefulkeyedmap, reducingstateflatmap, cachingmapstatehandler, immutablemapstate, mockmapstate, failingmapperstate
- **V3:** dummy, java, triggeringstatefulflatmapfunction, allow, stream, userfacingmapstate, user, feb, statefulflatmapper, put, key, statecreatingflatmap, raw, thread

### flink · llama 8b, wrong synonyms

#### FLINK-35764

- **original:** TimerGauge is incorrect when update is called during a measurement Description Currently in TimerGauge, the timer measures the time spent in a state (marked by markStart() and markEnd()). The current logic is as follows: markStart() bumps currentMeasurementStartTS and currentUpdateTS, while update() bumps currentUpdateTS currentCount stores the time in the state within this update interval When calling markEnd(), the time since currentMeasurementStartTS is added to the currentCount When calling update(), the time since currentUpdateTS is added to the currentCount, and the currentCount is used to update the gauge value The intent is that a state can span across two update intervals (by calling markStart() -> update() -> markEnd()). However, the results will be incorrect, since the time between markStart() and update() will be counted in the first update
- **degraded:** ChronoDial is malfunctioning when refresh is invoked during a reading Here is the rewritten text: Title: ChronometerDial is incorrect when refresh is called during a reading Description: Description Currently in ChronometerDial, the chronometer measures the duration spent in a condition (indicated by flagBegin() and flagFinish()). The current methodology is as follows: flagBegin() boosts currentReadingStartTS and currentRevisionTS, while refresh() boosts currentRevisionTS currentTotal stores the duration in the condition within this revision cycle When calling flagFinish(), the time since currentReadingStartTS is added to the currentTotal When calling refresh(), the time since currentRevisionTS is added to the currentTotal, and the currentTotal is used to update the dial value The intention is that a condition can span across two revision cycles (by calling flagBegin() -> refresh() -> fl …
- **lost terms (3):** `end` (662 tasks; 33% → `flink-end-to-end-tests/`); `gauge` (26 tasks; 38% → `flink-runtime/src/main/java/org/apache/flink/runtime/metrics/`); `timer` (174 tasks; 56% → `flink-streaming-java/`)
- **B:** take, control, means, whether, line, reload, times, formatter, takes, again, bucketsbuilder, sender, checkpointtype
- **RM3:** pattern, match, null, window, file, fix, order, example, remote, column, event, state, table
- **E3:** recreate, period, continuousrefreshhandler, materialization, whencurrenttimeplusminretentionlargerthancurrentcleanuptimetimerisupdat, reltimeindicatorconvertertest, timerreaderfunction, testtimestampaddwithwrongtimestampinterval, changelogstreamhandlereaderwithcache, whencurrenttimeplusminretentionsmallerthancurrentcleanuptimenonewtimerregister, continuousrefreshhandlerserializer, reltimeindicatorconverter, testrefreshhandler
- **V3:** take, pattern, recreate, control, match, period, mean, null, continuousrefreshhandler, whether, window, materialization, line

#### FLINK-4602

- **original:** Move RocksDB backend to proper package Right now the package is org.apache.flink.contrib.streaming.state, it should probably be in org.apache.flink.runtime.state.rocksdb.
- **degraded:** Rename the Database Engine's underlying Storage System to be in the correct Library Folder (not provided) Description: Right now the module is housed in a folder called "contrib", it should probably be nestled within a folder called "runtime".
- **lost terms (4):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `db` (426 tasks; 36% → `flink-state-backends/`); `rock` (323 tasks; 48% → `flink-state-backends/`); `rocksdb` (95 tasks; 51% → `flink-state-backends/`)
- **B:** temporary, tempfolder, methods, loaded, temp, misses, directory, clean, plugins, doesn, outgoing, extracted, rocksdbstatebackend
- **RM3:** flink, stream, add, data, api, transformation, expression, connector, dependency, purpose, clarification, aws, kinesi
- **E3:** dbcee, moduleentry, sqlusemodul, dbde, dbef, bloblibrarycachemanager, librarycacheentry, testexecutesqlwithusemodul, testexecutesqlwithuseunloadedmodul, sqlunloadmodule, dbbe, management, sqlloadmodule
- **V3:** temporary, flink, dbcee, tempfolder, stream, moduleentry, method, add, sqlusemodul, load, data, dbde, temp

#### FLINK-34896

- **original:** Migrate CorrelateSortToRankRule
- **degraded:** Reorganize SimilarityMatcherToHierarchyAlgorithm
- **lost terms (2):** `correlate` (47 tasks; 45% → `flink-table/flink-table-planner/src/`); `rank` (59 tasks; 37% → `flink-table/flink-table-planner-blink/src/`)
- **B:** families, abstractinvokable, replacer, construction, matches, roots, isnullable, matchers, classes, describes, sampling, casting, live
- **RM3:** jaccard, example, table, add, gelly, metric, topology, edg, neighbor, flink, method, graph, sep
- **E3:** reusingsortmergecogroupiteratoritcase, reusingsortmergeinnerjoiniteratoritcase, reusingsortmergeouterjoiniteratoritcase, reorder, reorganizable, joinreorderitcasebase, reusingsortmergecogroupiterator, joinreorderitcase, implementation, bushy, sortmergejoiniteratortest, nonreusingsortmergecogroupiteratoritcase, sortmergejoin
- **V3:** family, jaccard, reusingsortmergecogroupiteratoritcase, abstractinvokable, example, reusingsortmergeinnerjoiniteratoritcase, replacer, table, reusingsortmergeouterjoiniteratoritcase, construction, add, reorder, match

#### FLINK-36262

- **original:** Avoid unnecessary String concatenations in the RexFieldAccess constructor: port fix for CALCITE-5965 In case of tables with deeply nested structures this issue with unnecessary String concatenations in the RexFieldAccess constructor started to play significant role and we faced it already. Since the fix (CALCITE-5965) is only in Calcite 1.36.0 it can take a long time before it comes with Calcite upgrade (currently there are 1.33 and 1.34 in ready for review only)
- **degraded:** Avoid unnecessary Text amalgamations in the DataFieldNavigator creator: port fix for QueryOptimizer-1234 Here is the rewritten text: Title: Avoid unnecessary Page layouts in the QueryBuilder creator: port fix for BugTracker-1234 Description: In case of databases with complex hierarchies this issue with unnecessary Text merging in the QueryBuilder creator started to play significant role and we faced it already. Since the fix (BugTracker-1234) is only in Database 2.12.0 it can take a long time before it comes with Database upgrade (currently there are 2.9 and 2.10 in ready for review only)
- **lost terms (4):** `calcite` (301 tasks; 35% → `flink-libraries/`); `deeply` (5 tasks; 40% → `flink-libraries/`); `rex` (73 tasks; 37% → `flink-table/flink-table-planner/src/`); `structur` (47 tasks; 43% → `flink-table/flink-table-common/src/`)
- **B:** remove, constant, documentation, related, instead, code, usage, section, sub, inline, upgrading, canal, unboxing
- **RM3:** release, doc, filter, flink, table, documentation, java, runtime, method, lookup, canal, apache, update
- **E3:** sid, even, dataview, focu, mysql, consum, empty, varchar, translate, serializable, cursor, filter, implementation
- **V3:** documentation, filter, canal, remove, release, sid, constant, doc, even, dataview, relat, flink, focu

#### FLINK-35389

- **original:** Implement List Async State API for ForStStateBackend
- **degraded:** Add Synchronous Data Synchronization Functionality for Database Engine
- **lost terms (2):** `backend` (493 tasks; 33% → `flink-runtime/src/main/java/org/apache/flink/runtime/state/`); `st` (29 tasks; 41% → `flink-state-backends/`)
- **B:** implement, querying, asynchronously, adds, asynchronous, internally, support, blocker, accessible, expressed, canal, v2, checkpointtype
- **RM3:** name, checkpoint, state, value, interfac, api, catalog, base, introduce, flink, meta, statement
- **E3:** synchronousbagkvruntimestate, synchronouskvruntimestate, relationship, sync, datatypehintonscalarfunctionasync, synchronousmergingruntimestate, inclusive, dbcee, synchronizedstreamtaskactionexecutor, synchronousvalueruntimestate, dbdb, concrete
- **V3:** implement, name, synchronousbagkvruntimestate, query, checkpoint, synchronouskvruntimestate, asynchronously, state, relationship, add, value, sync

