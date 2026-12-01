# exp20 — does boyan bring the project's words back?

python restore.py sonar flink   -> exp20/restore.md

For every base (a degraded query: O−T, the title alone, each model retelling) and every task:
  R      the project terms of O that the base lost (queries2 ORC: words the code knows, < 2 % of past
         tasks, not in the base), as stems
  added  the words a translator adds from the base alone: boyan (D-masks words + 3 names), RM3
         (feedback from BM25 over past tasks, as many words), RND (as many random boyan names)
  recall      |added ∩ R| / |R|                — the lost terms brought back
  gold prec.  share of the added words that are rare words (< 2 % of past tasks) of the files the
              task changed (path words and the names those files define, svitovyd map) — pointing at
              the right code; common path words (sonar, server, main) are left out
  new gold    added gold words not in the base — what the translation newly points at
Paired Wilcoxon B vs RM3 and B vs RND per task. Examples: 3 tasks per base, chosen at random (seed 1)
among the tasks with a lost term — not picked by result.


## sonar

| degraded query | tasks with a lost term | lost terms / query | recall B | RM3 | RND | B vs RM3 p | gold prec. B | RM3 | RND | new gold words / query B | RM3 | RND | B vs RM3 p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − project terms (no model) | 185 | 7.2 | **0.107** | 0.110 | 0.015 | 0.87 | **0.055** | 0.024 | 0.020 | **0.69** | 0.30 | 0.26 | 2e-06 |
| title only | 156 | 6.4 | **0.113** | 0.069 | 0.006 | 0.0016 | **0.098** | 0.029 | 0.023 | **0.95** | 0.36 | 0.29 | 7.3e-13 |
| qwen3.6 35b, general words | 168 | 3.8 | **0.131** | 0.105 | 0.008 | 0.26 | **0.064** | 0.027 | 0.020 | **0.67** | 0.34 | 0.24 | 2e-05 |
| granite4.2 3b, simple words | 135 | 3.5 | **0.072** | 0.036 | 0.003 | 0.018 | **0.094** | 0.025 | 0.021 | **0.88** | 0.33 | 0.24 | 3.4e-09 |
| ministral 3b, wrong synonyms | 181 | 6.0 | **0.025** | 0.035 | 0.006 | 0.068 | **0.027** | 0.020 | 0.024 | **0.28** | 0.26 | 0.29 | 0.77 |
| llama3.1 8b, wrong synonyms | 177 | 4.4 | **0.082** | 0.082 | 0.010 | 0.93 | **0.045** | 0.024 | 0.026 | **0.45** | 0.31 | 0.31 | 0.047 |

### sonar: examples (**bold** = a lost term brought back, _italic_ = a word of the changed files)

- **sonar SONAR-22666, O − project terms (no model)**
  - original title: Reorganize email fields into new categories
  - degraded: Reorganize fields into new / CONTEXT / The new should be into logical sections for the user to through / WHAT / It should be possible as a user to select between two of Authentication / Authentication should consist of the followi
  - lost terms: email, categories, form, split, navigate, types, basic, username, password, host, port, protocol, address, prefix, subject, auth, client, secret, editing, overview
  - boyan: description, tab, multiple, tabs, _additional_, single, display, bitbucketauthenticationtab, **form**, keys, gradle, tutorial, l10n
  - RM3: sonar, project, search, permission, login, quality, hotspot, property, account, _selection_, name, assignee, add
- **sonar SONAR-23187, O − project terms (no model)**
  - original title: Some quality gates are not opening up because they have % in their name
  - degraded: Some quality are not opening up because they have % in their name / When going to this quality gate on Next 1, the page fails to load and shows an error message: / We see the same for this other quality gate. / I suspect it’s 
  - lost terms: gates, formatting, notice, function, react, router
  - boyan: conditions, failed, qualitygate, something, displayed, threshold, _overview_, above, **gates**, always, panel, l10n, destroy
  - RM3: project, condition, lin, number, key, measur, hotspot, display, issu, data, measure, security, first
- **sonar SONAR-22454, O − project terms (no model)**
  - original title: Fix coverage condition typo in built-in quality gate page
  - degraded: Fix coverage typo in quality gate page / CONTEXT / When you go to the quality gate, there is a typo in the coverage description. / WHAT / Fix the typo
  - lost terms: condition, built
  - boyan: **conditions**, qualitygate, **condition**, overall, overview, gates, detailed, covered, maintainability, qualitygateholder, localized, findbugs
  - RM3: code, thi, issu, project, rat, **condition**, order, fail, gat, sonar, key, mak
- **sonar SONAR-22694, title only**
  - original title: Improve SonarVB analysis
  - degraded: Improve SonarVB analysis
  - lost terms: general, net
  - boyan: scannerproperties, analyzed, analysispropertydto, scanner, analysismetadataholder, something, qube, analysisbuilder, analyses, master, build, bundled
  - RM3: rul, **net**, fix, minor, bug, support, clean, code, taxonomy, improvement, rule, description
- **sonar SONAR-23394, title only**
  - original title: Upgrade sonar-xml plugin to 2.11.0.5671
  - degraded: Upgrade sonar-xml plugin to 2.11.0.5671
  - lost terms: enable, downloading
  - boyan: pom, plugins, checkstyle, versions, release, bundled, backup, updates, upgrades, newer, tables, build
  - RM3: java, version, svn, latest, releas, jar, bundl, python, maven, configuration, analyzer, php
- **sonar SONAR-22486, title only**
  - original title: [SQ] Show group membership in user list when auto provisioning is enabled
  - degraded: [SQ] Show group membership in user list when auto provisioning is enabled
  - lost terms: scim, lab, hub, synced, something
  - boyan: **scim**, synchronization, memberships, automatic, enable, groups, **sync**, members, provisioningtype, groupuuid, tables, ratio
  - RM3: git, **hub**, sonar, add, **scim**, test, context, configuration, thi, **sync**, qube, permission
- **sonar SONAR-22693, qwen3.6 35b, general words**
  - original title: Improve SonarC# analysis
  - degraded: Improve C# code analysis / General improvements for the code analysis plugin for C# projects
  - lost terms: net
  - boyan: significant, analyzed, part, baseline, directly, point, analysismetadataholder, optimization, cross, displayed, build, legacy
  - RM3: fix, minor, sonar, performance, rul, misra, php, several, security, resolution, property, python
- **sonar SONAR-23259, qwen3.6 35b, general words**
  - original title: Quality Profile Changelog should reflect changes on severity of software qualities
  - degraded: The history of quality settings should show updates to the importance levels of those settings / Context / See /  / WHAT / With the new ability to customize the importance level of code attributes in the profile, the profile histo
  - lost terms: changelog, severity, software, event
  - boyan: above, clean, change, upgrade, changes, added, low, _impact_, specific, section, external, findbugs, sarif
  - RM3: issu, clean, **severity**, thi, api, project, taxonomy, rul, analysi, change, permission, **software**, branch
- **sonar SONAR-22486, qwen3.6 35b, general words**
  - original title: [SQ] Show group membership in user list when auto provisioning is enabled
  - degraded: Display team affiliation in the user directory when automatic account creation is turned on / When automatic account creation is active through external identity providers, the user directory currently only shows the count
  - lost terms: auto, provisioning, scim, lab, hub, synced, something
  - boyan: users, updated, via, **scim**, information, provider, admins, page, qube, automatically, providers, tables
  - RM3: sonar, thi, api, qube, **scim**, follow, search, system, authentication, local, disabl, **sync**
- **sonar SONAR-22699, granite4.2 3b, simple words**
  - original title: Update all lists to create React Query cache for the Smart Rating Component
  - degraded: Update all lists so the Smart Rating Component can use a React Query cache. / We need to update every place in the app where a list of components is fetched. Instead of making separate API calls for each component, we’ll u
  - lost terms: ensure, extra
  - boyan: analysis, tree, correct, past, page, branches, help, usebadgetokenquery, load, remove, live, _retrieve_, urls
  - RM3: authentication, migrate, branch, current, link, move, context, display, change, activity, select, hotspot, request
- **sonar SONAR-22486, granite4.2 3b, simple words**
  - original title: [SQ] Show group membership in user list when auto provisioning is enabled
  - degraded: Show group membership for users when auto provisioning is on. / When auto provisioning is turned on (like SCIM, GitLab, or GitHub), the system currently shows only the number of groups a user belongs to on the Users page. 
  - lost terms: something
  - boyan: synchronization, synchronisation, automatic, memberships, permissions, provisioningtype, githubstatusenabled, managed, enable, enabled, lab, hub, scim
  - RM3: sonar, qube, team, permission, context, enabl, display, add, administrator, summary, gitlab, synchronization, updat
- **sonar SONAR-22887, granite4.2 3b, simple words**
  - original title: Improve Secret Detection analysis: remove FPs for S6338 following the Scanner for DotNet release scanning all files
  - degraded: Improve Secret Detection to avoid false positives for S6338 after scanning all files with the DotNet scanner. / We are improving secret detection and removing false positives (FPs) caused by S6338 when scanning projects.as
  - lost terms: release, scans, detected, raised
  - boyan: algorithm, dotnetcore, optimization, allow, **detect**, executable, framework, changed, sha, yaml, build, expose
  - RM3: analysi, rul, sonar, fix, support, pattern, thi, run, parallel, specification, logic, **release**
- **sonar SONAR-22676, ministral 3b, wrong synonyms**
  - original title: Remove the use of deprecated StatusPrinter in favor of StatusPrinter2
  - degraded: **"Fix the old 'DisplayOutputter' to use the brand-new 'ConsoleLogger' instead of its broken 'TextShow' system."** / **Fixing the old error checker so it doesn’t mess up the build system anymore** /  / **WHAT** / We tried swappi
  - lost terms: printer, logback, cause, sonarqube, public, repo, rolled, term
  - boyan: because, message, displayed, deprecation, level, until, case, add, now, change, clipboard, footer, second
  - RM3: browser, page, thi, link, analysi, symlink, click, log, user, report, application, suspend, statu
- **sonar SONAR-23194, ministral 3b, wrong synonyms**
  - original title: Project, Application, and Portfolio dashboards can be toggled between modes
  - degraded: **"My fancy new ‘data visualizer’ and ‘screen display’ show how I can switch between ‘view modes’ for my ‘work samples’!"** / **Context:** / Make sure folks who switch from the *old* system to the *new* version get a smooth 
  - lost terms: portfolio, ensure, remains, overall
  - boyan: automatically, different, because, features, previous, now, case, directly, instead, correctly, infos, upgrade, levels
  - RM3: project, page, issu, number, measur, user, info, plugin, see, update, add, available, pag
- **sonar SONAR-22473, ministral 3b, wrong synonyms**
  - original title: MSSQL driver version is misaligned in sonar.properties file
  - degraded: **"The weird old config file says the dodgy database tool is out of sync with its random new settings."** / **Issue:** / The **new "SQLite" plugin** in the **confidential "build" settings** keeps getting the **wrong "version
  - lost terms: mssql, driver, jdbc, official
  - boyan: previous, because, upgrade, instead, being, running, case, warning, again, based, submitter, homepage, compatibility
  - RM3: sonar, qube, thi, documentation, start, fil, portfolio, homepage, user, web, name, button, component
- **sonar SONAR-22693, llama3.1 8b, wrong synonyms**
  - original title: Improve SonarC# analysis
  - degraded: Enhance RadarSharp inspection / (no title) /  / Description: / General enhancements for the RadarTool for Java inspectors.
  - lost terms: net
  - boyan: architecture, protection, nevertrustuserinput, controlled, extended, special, getdescription, management, sections, moreinforuledescription, driver, l10n, standards
  - RM3: sonar, rule, property, thi, sett, key, hierarchy, improve, rul, version, licens, null, differential
- **sonar SONAR-23199, llama3.1 8b, wrong synonyms**
  - original title: Update Bitbucket Pipelines tutorials
  - degraded: Revamp GitHub Workflow documentation / Update Waterfall Tutorials /  / Description: / CONTEXT / We need to refresh the Workflow Engine and review the Jenkins Tutorial after the new release of the Inspector Toolbox Docker 11.1 / WHAT
  - lost terms: bitbucket, pipelines, pipe, lab, cli
  - boyan: githubactiontutorial, **lab**, automatically, allset, now, **pipelines**, sentence, tutorialstep, secretstep, githubactions, yaml, _tutorial_, jenkins
  - RM3: action, sonar, link, **bitbucket**, scm, thi, family, **lab**, latest, pipeline, token, scanner, github
- **sonar SONAR-22492, llama3.1 8b, wrong synonyms**
  - original title: Implement a helper to convert a position in a raw JSON to a path in a parsed JSON
  - degraded: Implement a gadget to translate a coordinate in a uncooked YAML to a route in a decoded XML. / Here is the rewritten issue description: /  / CONTEXT / As part of our exploration sprint to integrate Jupyter Notebooks into our pro
  - lost terms: position, json, parsed, range
  - boyan: title, directly, still, instead, security, redundant, now, move, fix, page, pullrequestdecorationbinding, l10n, transition
  - RM3: secondary, api, sonar, page, hotspot, doesn, properly, message, scm, multi, inside, start, text

## flink

| degraded query | tasks with a lost term | lost terms / query | recall B | RM3 | RND | B vs RM3 p | gold prec. B | RM3 | RND | new gold words / query B | RM3 | RND | B vs RM3 p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O − project terms (no model) | 191 | 6.8 | **0.102** | 0.108 | 0.008 | 0.8 | **0.074** | 0.032 | 0.020 | **0.91** | 0.40 | 0.25 | 1.3e-09 |
| title only | 129 | 6.8 | **0.045** | 0.044 | 0.003 | 0.31 | **0.118** | 0.033 | 0.016 | **1.35** | 0.43 | 0.21 | 8.5e-17 |
| qwen3.6 35b, general words | 184 | 4.3 | **0.089** | 0.076 | 0.008 | 0.22 | **0.053** | 0.030 | 0.024 | **0.61** | 0.39 | 0.30 | 0.00045 |
| granite4.2 3b, simple words | 147 | 4.3 | **0.148** | 0.085 | 0.001 | 0.00096 | **0.107** | 0.036 | 0.021 | **1.24** | 0.46 | 0.26 | 1.6e-13 |
| ministral 3b, wrong synonyms | 190 | 5.7 | **0.033** | 0.022 | 0.004 | 0.84 | **0.027** | 0.016 | 0.021 | **0.32** | 0.21 | 0.27 | 0.019 |
| llama3.1 8b, wrong synonyms | 183 | 3.9 | **0.076** | 0.060 | 0.001 | 0.66 | **0.045** | 0.027 | 0.019 | **0.54** | 0.35 | 0.24 | 0.011 |

### flink: examples (**bold** = a lost term brought back, _italic_ = a word of the changed files)

- **flink FLINK-35062, O − project terms (no model)**
  - original title: Migrate RewriteMultiJoinConditionRule
  - degraded: 
  - lost terms: migrate, rewrite, multi, condition, rule
  - boyan: 
  - RM3: 
- **flink FLINK-36368, O − project terms (no model)**
  - original title: Fix subtask management in CommittableCollector
  - degraded: Fix management in / is by a and may handle a number of tasks committables. / Currently, rewrites the id to its upon a However, this makes it impossible to if a has sent all committables or not. / I propose to rewriting the id 
  - lost terms: subtask, committable, collector, owned, specific, committer, upstream, emitting, owner, receiving, summary, track, stop, rewrite, emission
  - boyan: even, **committable**, solely, responsible, still, relevant, actually, committed, **subtasks**, added, rocksdbstatebackend, bufferwritingresultpartition, checkpointtype
  - RM3: job, manager, operator, master, input, stream, leader, flink, explicit, mapp, checkpoint, session, backend
- **flink FLINK-32688, O − project terms (no model)**
  - original title: Remove deprecated exception history fields
  - degraded: Remove exception fields / The fields were already as (see but were not discussed as part of a FLIP. Working on this issue would creating a FLIP to the REST API change.
  - lost terms: deprecated, history, marked, require, cover
  - boyan: existing, methods, interfaces, versioning, implementations, internally, related, apis, adding, extend, historyserver, unavailable, ctor
  - RM3: flink, time, prefix, path, **history**, directory, process, option, python, operator, clas, default, indicator
- **flink FLINK-36064, title only**
  - original title: Refactor REST API for Client and Operator Coordinator Communication to Use operatorUid.
  - degraded: Refactor REST API for Client and Operator Coordinator Communication to Use operatorUid.
  - lost terms: relies, send, submission, compiled, within, accessing, address, modify, transitioning
  - boyan: operatorid, operatorcoordinator, _coordination_, oneinputstreamoperator, coordinationrequesthandler, coordinationresponse, coordinationrequest, operatorevent, stateless, operatoridgenerator, undefined, restclient, upgrading
  - RM3: test, flink, sink, stream, end, jackson, thi, java, org, apache, add, support, message
- **flink FLINK-35411, title only**
  - original title: Optimize buffer triggering of async state requests
  - degraded: Optimize buffer triggering of async state requests
  - lost terms: draining, performs, sleep, cpu, overhead, polling, mails, optimized, notify
  - boyan: request, queued, asynchronous, holding, _staterequestbuffer_, sending, deque, _callback_, staterequest, addfirst, coder, canceller, pool
  - RM3: pool, exception, checkpoint, channel, timeout, thi, thread, network, read, local, write, available, task
- **flink FLINK-36262, title only**
  - original title: Avoid unnecessary String concatenations in the RexFieldAccess constructor: port fix for CALCITE-5965
  - degraded: Avoid unnecessary String concatenations in the RexFieldAccess constructor: port fix for CALCITE-5965
  - lost terms: tables, deeply, nested, structures, role, faced, take, upgrade, ready
  - boyan: rexnode, rexbuilder, binding, reflection, rel, collation, literal, rexfieldvariable, fieldname, variable, mergeable, arithmetic, relnode
  - RM3: org, apache, java, flink, rel, join, table, rule, planner, hep, expression, scala, code
- **flink FLINK-35109, qwen3.6 35b, general words**
  - original title: Add support for Flink 1.20-SNAPSHOT in Flink Kafka connector and drop support for 1.17 and 1.18
  - degraded: Update the messaging integration to work with the latest development version of the streaming engine and remove compatibility with older releases / The connector currently fails to compile against the latest development ve
  - lost terms: drop, upgrade, comment, higher
  - boyan: versions, **upgrade**, major, stable, website, problems, compatible, rely, since, incompatible, title, extracted, releasing
  - RM3: flink, add, automatically, example, master, data, please, scala, kafka, step, hadoop, commit, apache
- **flink FLINK-36390, qwen3.6 35b, general words**
  - original title: Remove deprecate RichFunction#open(Configuration)
  - degraded: Remove the deprecated open method that takes a configuration object
  - lost terms: rich
  - boyan: removed, calls, setter, genericinputformat, overloaded, setters, methods, genericinputsplit, parameter, defaults, executionconfig, tags, checkpointedfunction
  - RM3: state, _converter_, execution, graph, fold, util, config, update, temporary, referenc, been, public, thi
- **flink FLINK-33677, qwen3.6 35b, general words**
  - original title: Remove flink-conf.yaml from flink dist
  - degraded: Delete the configuration file from the distribution package / A recent update allows the system to read standard text-based configuration files. A new config file has been added for this purpose. To keep older versions wor
  - lost terms: conf, yaml, dist, ensure, compatibility, parser
  - boyan: removed, _deprecated_, existing, since, behaviour, directory, removal, instead, removing, remove, checkpointtype, title, providers
  - RM3: flink, branch, releas, master, apache, default, minor, mode, credit, japicmp, checkpoint, value, log
- **flink FLINK-35965, granite4.2 3b, simple words**
  - original title: Add ENDSWITH function
  - degraded: Add an ENDSWITH function. / The function checks if a string (or binary) ends with another string (or binary). It returns true if the first string ends with the second, false otherwise. For example, ENDSWITH('SparkSQL', 'SQ
  - lost terms: syntax, expression
  - boyan: _regex_, _substring_, **syntax**, _trim_, _regexp_, parses, specified, _character_, specifies, lines, _cosh_, _conditional_, _arithmetic_
  - RM3: array, **expression**, select, see, **syntax**, element, _split_, _regexp_, _concat_, _index_, order, _regex_, _substr_
- **flink FLINK-4602, granite4.2 3b, simple words**
  - original title: Move RocksDB backend to proper package
  - degraded: Move RocksDB backend to its own package. / The current package for RocksDB is org.apache.flink.contrib.streaming.state, but it should be moved to org.apache.flink.runtime.state.rocksdb.
  - lost terms: proper
  - boyan: _rocksdbstatebackend_, _statebackend_, rocksdbkeyedstatebackend, _rocksdboptions_, rocksdboperationutils, _incremental_, rocksdbstatebackendconfigtest, _embeddedrocksdbstatebackend_, _rocksdbconfigurableoptions_, rocksdbkvstateinfo, follows, _rocks_
  - RM3: java, key, task, operator, configuration, snapshot, util, abstract, restore, exception, jar, create
- **flink FLINK-34168, granite4.2 3b, simple words**
  - original title: Refactor all callers that using the public Xxx getXxx(String key) and public void setXxx(String key, Xxx value)
  - degraded: Refactor all callers that use public methods like getXxx(String key) and setXxx(String key, Xxx value). / We need to update all code that calls the public methods `getXxx(String key)` and `setXxx(String key, Xxx value)` to
  - lost terms: void
  - boyan: override, getkey, tostring, valueof, password, method, username, backing, delegating, values, associated, _exposed_
  - RM3: option, config, configuration, state, long, flink, default, deprecate, stream, recommend, thi, static
- **flink FLINK-35062, ministral 3b, wrong synonyms**
  - original title: Migrate RewriteMultiJoinConditionRule
  - degraded: **"Shift and mix the new data filter settings for the old system’s logic tweaks"**
  - lost terms: migrate, rewrite, multi, condition, rule
  - boyan: fall, real, zone, environmentsettings, operating, generation, retention, operatingsystem, timezone, means, localhost, tableau, aggfunctions
  - RM3: bas, graph, test, file, hive, flame, rng, algorithm, table, subpartition, entropy, add, job
- **flink FLINK-36369, ministral 3b, wrong synonyms**
  - original title: Move deprecated user-visible classes in table modules to the legacy package to make it easier to delete them later
  - degraded: *"Shift old, unused parts of the screen’s layout files into the old-school section so they’re simpler to toss away later."*
  - lost terms: move, deprecated, visible, modules, package, delete
  - boyan: _keep_, chunks, removed, changes, still, removing, projects, major, backwards, alone, branch, closurecleaner, log4j
  - RM3: html, file, documentation, add, license, redirect, stream, chang, checkpoint, remove, jquery, site, baseurl
- **flink FLINK-32688, ministral 3b, wrong synonyms**
  - original title: Remove deprecated exception history fields
  - degraded: **"Delete old error logs from unused functions that are no longer supported"** / The old error tracking sections were left behind and marked for removal (see the old error log details) but were never talked about in the la
  - lost terms: deprecated, history, require, cover
  - boyan: updated, still, updates, keep, removed, change, documentation, versions, missed, already, logger, writemode, filecache
  - RM3: flink, documentation, link, remove, version, table, chinese, join, still, remov, python, add, dev
- **flink FLINK-35177, llama3.1 8b, wrong synonyms**
  - original title: Datagen examples in documentation do not compile
  - degraded: Dataset illustrations in manual don't assemble / Here is the rewritten issue description: /  / Title: (same as before) /  / Description: / Currently, the examples look like this: / AlgorithmicProcedure<Long, Long> algorithmicProcedure
  - lost terms: datagen, compile, generator, double, rate, limiter
  - boyan: inline, odd, example, family, column, apis, section, text, mul, words, valve, passes, multiplexer
  - RM3: flink, language, watermark, default, field, happen, algorithm, user, kafka, source, valu, kinesi, thread
- **flink FLINK-36390, llama3.1 8b, wrong synonyms**
  - original title: Remove deprecate RichFunction#open(Configuration)
  - degraded: Remove retire FancyMethod#launch(Settings)
  - lost terms: rich
  - boyan: containers, environmentsettings, removed, removal, methods, tableenvironment, deprecated, defaults, calls, hasmethod, launch, buckets, glossary
  - RM3: task, fork, unnecessary, flink, config, manager, configuration, token, count, option, thi, part, cleanup
- **flink FLINK-34082, llama3.1 8b, wrong synonyms**
  - original title: Remove deprecated methods of Configuration in 2.0
  - degraded: Eliminate outdated features of Settings in Beta Version 2.
  - lost terms: deprecated
  - boyan: environmentsettings, website, versions, major, stable, dev, latest, https, downgrade, documentation, stages, sqlclient, title
  - RM3: bump, remove, watermark, alignment, release, orc, vertex, flink, kafka, hadoop, thi, current, jekyll

