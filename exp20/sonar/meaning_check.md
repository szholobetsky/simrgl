# exp20 — meaning check, sonar (30 random tasks, seed 20)

For each pair: does G keep the meaning of O? Write **yes / partly / no** after `verdict:`; a note if useful.
Also mark `terms:` **kept** if G still names a product-specific thing (it should not).

## 1. SONAR-23259

**O title:** Quality Profile Changelog should reflect changes on severity of software qualities

**O description:** Context
See 
WHAT
With the new capability of. customizing the severity of software qualities in the quality profile, the quality profile changelog also needs to be changed.
When the severity of software quality is changed, a new changelog entry should appear, for example.
- Severity for Software Quality “Maintainability” set to “HIGH”
severity of software quality is changed can be changed in the following event:
- When user customize the severity of a software quality in the UI in MQR mode
- When user customize the severity of an issue in the UI in Standard mode. (Which also affects the software quality)

**G title:** The history of quality settings should show updates to the importance levels of those settings

**G description:** Context
See

WHAT
With the new ability to customize the importance level of code attributes in the profile, the profile history log must be updated.
When the importance level of a code attribute is changed, a new entry should appear in the log, for example:
- Importance level for code attribute “Maintainability” set to “HIGH”

The importance level can be changed in these situations:
- When a user adjusts the importance level of a code attribute in the interface while using the advanced mode
- When a user adjusts the importance level of an issue in the interface while using the standard mode (which also affects the code attribute)

verdict: 
terms: 
note: 

## 2. SONAR-23261

**O title:** [FE] Allow to customize impact severities

**O description:** (empty)

**G title:** Allow users to change how serious different problems are considered

**G description:** (empty)

verdict: 
terms: 
note: 

## 3. SONAR-23466

**O title:** Rules indexing is not happening consistently

**O description:** CONTEXT
In the context of we have added 2 built-in rules. Built-in rules are rules that are not coming from plugins. As a consequence, the strategy to detect if a rule has been updated needed to be refactored.
WHAT
The RuleRegistrant class goal is to register rule changes at startup, both for technical purposes (DB / ES changes), but also for functional needs (like quality profile changelog).
There is also a mechanism to detect that the Elast Search index is corrupted or missing, and in this case all rules should be indexed again.
Something has been broken by and now, when the data/es folder is deleted, it is re-created but the rule index is empty.
Steps to reproduce:
- start a fresh SQ 10.7, login and navigate to the rules section. It should contain many rules + facets.
- stop the

**G title:** The process of organizing rules is not occurring reliably

**G description:** Context
We added two system-defined rules that do not come from extensions. This required changing how we check if a rule has been modified.

What
The component responsible for recording rule updates at startup handles both technical tasks, such as database and search engine changes, and functional needs like updating the quality profile history. It also checks if the search index is damaged or missing, triggering a full re-indexing of all rules when necessary. A recent change broke this process. Now, deleting the data folder causes it to be recreated, but the rule list remains empty.

Steps to reproduce:
- Launch a fresh version of the software, log in, and go to the rules section. It should show many rules and filters.
- Stop the

verdict: 
terms: 
note: 

## 4. SONAR-22727

**O title:** Projects use the new ratings

**O description:** CONTEXT
In context of the the projects should now display the new rating based on software qualities.
WHAT
- Introduce new metrics to the following endpoints:
- api/measures/component
- api/measures/component_tree
- api/measures/search
- api/measures/search_history
- api/components/search_projects
Old Rating metric | New Rating metric
sqalerating | softwarequalitymaintainabilityrating
newmaintainabilityrating | newsoftwarequalitymaintainabilityrating
reliabilityrating | softwarequalityreliabilityrating
newreliabilityrating | newsoftwarequalityreliabilityrating
securityrating | softwarequalitysecurityrating
newsecurityrating | newsoftwarequalitysecurityrating
securityreviewrating | softwarequalitysecurityreviewrating
newsecurityreviewrating |

**G title:** Items display updated scores

**G description:** The project listings should now show a new quality score based on software attributes.

Add the new metrics to these data retrieval addresses:
- the component measure address
- the component tree measure address
- the search measure address
- the search history measure address
- the project search address

Old metric name | New metric name
sqalerating | softwarequalitymaintainabilityrating
newmaintainabilityrating | newsoftwarequalitymaintainabilityrating
reliabilityrating | softwarequalityreliabilityrating
newreliabilityrating | newsoftwarequalityreliabilityrating
securityrating | softwarequalitysecurityrating
newsecurityrating | newsoftwarequalitysecurityrating
securityreviewrating | softwarequalitysecurityreviewrating
newsecurityreviewrating |

verdict: 
terms: 
note: 

## 5. SONAR-22323

**O title:** Fix a11y issues on PR Overview page

**O description:** CONTEXT
This is based on issues raised by Deque during their a11y audit of SQ
WHAT
- The coverage and duplication SVG indicators are missing an alternative text (1744140)
- The analysis warning link to “See details” doesn’t convey clearly it’s purpose, it should be improved either with a better text or with an aria-label or aria-description (1744260)
- Similar to the overview page, the card titles act as heading for the page but are not implemented as such (1744146)

**G title:** Fix accessibility problems on the pull request summary screen

**G description:** CONTEXT
This is based on issues raised by accessibility experts during their audit of the software

WHAT
- The visual indicators for coverage and duplication are missing alternative text
- The link to view details does not clearly convey its purpose; it should be improved with better text or an accessible label
- Similar to the main summary screen, the card titles function as headings but are not marked up as such

verdict: 
terms: 
note: 

## 6. SONAR-22939

**O title:** Compute-engine analysis fails with plugin not used by scanner error

**O description:** CONTEXT
The sonar-iac implements some rules (e.g. S6437) for Java Frameworks like Spring and Micronaut. Those rules in sonar-iac raise issues on .properties & .yaml files. When analysis runs without Java sensor, it causes this error and fails the analysis:
IllegalStateException: The rule java:S6437 is declared to come from plugin java, but this plugin was not used by scanner.
WHAT
This case should be gracefully handled instead of failing the analysis.
We have no way of knowing if the rule definition has changed or not, so to avoid any noise for the user, we should backdate the issue if the plugin is not found.

**G title:** Analysis fails with a plugin not used by the scanner error

**G description:** CONTEXT
The infrastructure-as-code analyzer implements rules for Java frameworks like Spring and Micronaut. These rules raise issues on properties and yaml files. When analysis runs without the java sensor, it causes this error and fails the analysis:
A system error occurs because a rule is declared to come from a plugin that was not used by the scanner.
WHAT
This case should be gracefully handled instead of failing the analysis.
We have no way of knowing if the rule definition has changed or not, so to avoid any noise for the user, we should backdate the issue if the plugin is not found.

verdict: 
terms: 
note: 

## 7. SONAR-22298

**O title:** Clipboard a11y issues

**O description:** - Clipboard loses focus
- After clicking on a ClipboardIconButton, the focus is lost and resets to the start of the page.
- This is visible in the Hotspots page, among others
- Clipboard doesn’t announce status
- when copying, the tooltip content is not announced (for screen readers)

**G title:** Accessibility problems with copying and pasting content

**G description:** Accessibility problems with the copy function
- The input field loses focus
- After clicking the button that copies text to the system clipboard, the user's focus disappears and returns to the top of the page.
- This happens on the list of items page, among others
- The action is not announced for screen readers
- When copying, the message that appears briefly is not spoken aloud

verdict: 
terms: 
note: 

## 8. SONAR-22797

**O title:** Improve IaC analysis

**O description:** Release notes - SonarIac - 1.33.1
Bug
SONARIAC-1581 Issue is reported on incorrect line with Go variable declaration
SONARIAC-1585 Filter shouldn't be pre-filtered from SonarLint module file system
Task
SONARIAC-1583 Remove the interface "ChecksGoTemplate"

**G title:** Improve infrastructure as code analysis

**G description:** Release notes - Infrastructure as Code analysis tool
Bug
Issue is reported on incorrect line with Go variable declaration
Filter shouldn't be pre-filtered from module file system
Task
Remove the interface for checking Go templates

verdict: 
terms: 
note: 

## 9. SONAR-22315

**O title:** Fix a11y issues on Branches & PRs page

**O description:** CONTEXT
This is based on issues raised by Deque during their a11y audit of SQ
WHAT
- Quality Gate status aria-label should be replaced by aria-describedby
- Rename branch form field isn’t attached to its label
- The “keep when inactive“ switches all have the same name. They should include the branch context

**G title:** Improve accessibility on the branches and pull requests screen

**G description:** CONTEXT
This is based on issues raised by accessibility experts during their audit of the software

WHAT
- The descriptive text for the quality check status should be linked using a different attribute instead of an alternative label
- The input field for renaming a branch is not properly connected to its visible title
- All the toggle switches for keeping items when inactive have identical identifiers. They should include information about which specific item they control

verdict: 
terms: 
note: 

## 10. SONAR-23321

**O title:** Improve SonarText analysis

**O description:** (empty)

**G title:** Improve text quality analysis

**G description:** (empty)

verdict: 
terms: 
note: 

## 11. SONAR-22717

**O title:** [FE] Update 'change in calculation' badge

**O description:** CONTEXT
As part of introducing the new rating system, users will need to reanalyze their projects or recompute portfolios in order to see new ratings. We want to highlight those projects and portfolios that will need to be updated.
WHAT
Portfolios list
When a portfolio doesn’t have new ratings, a badge should be shown accompanied by a popover
Projects list/Portfolio breakdown
When a project doesn’t have new ratings, a badge should be shown

**G title:** Update the notification icon for price changes

**G description:** CONTEXT
To support the new rating system, users must reanalyze their projects or recalculate portfolios to view updated ratings. We need to visually indicate which items require this update.

WHAT
Portfolios list
Display a badge with a tooltip for portfolios that lack new ratings.

Projects list and portfolio breakdown
Display a badge for projects that lack new ratings.

verdict: 
terms: 
note: 

## 12. SONAR-22296

**O title:** Fix a11y issues on Hotspots page

**O description:** CONTEXT
This is based on issues raised by Deque during their a11y audit of SQ
WHAT
- The tabs do not work properly, see Deque issues for details
- Review priority in the sidebar should be a heading
- “No results” message is an h1 but it shouldn’t be a heading
- “No results” should be announced
- The number of results when switching the status filter in the sidebar should be announced (Confirm with UX maybe?)

**G title:** Fix accessibility issues on the interactive map page

**G description:** CONTEXT
This addresses accessibility concerns identified during an external audit.

WHAT
- The tab navigation is malfunctioning; refer to the audit report for specifics.
- The priority section in the side panel must be marked as a heading.
- The message indicating no items were found is currently coded as a main heading but should not be.
- Screen readers must vocalize the no results message.
- The count of items displayed when changing the status filter in the side panel must be announced to screen reader users (verify with the design team).

verdict: 
terms: 
note: 

## 13. SONAR-23124

**O title:** Security fix (SSF-644)

**O description:** Revised CVSS rating based on base and temporal factors: 4.7
More details will be provided later.

**G title:** Security update

**G description:** Updated security score based on initial and ongoing risk factors: 4.7
Further information will follow.

verdict: 
terms: 
note: 

## 14. SONAR-22997

**O title:** Add telemetry for Openshift

**O description:** CONTEXT
We want to track the number of instances running on Openshift.
WHAT
We shall track this number based both on telemetry and support info files.
We want to know:
- What Openshift version is being used
- If the helm chart is running on Openshift
- If the Openshift flag is enabled

**G title:** Add monitoring data collection for the container management platform

**G description:** CONTEXT
We want to track the number of instances running on a cloud platform.
WHAT
We shall track this number based both on telemetry and support info files.
We want to know:
- What version of the platform is being used
- If the deployment package is running on the platform
- If the platform flag is enabled

verdict: 
terms: 
note: 

## 15. SONAR-22646

**O title:** Improve logic for rendering jupyter notebook code issue indicators

**O description:** CONTEXT
WHAT
The current solution depends on a standard delay of hljs rendering the CSS IDs used to bind the react portals that render the LineIssuesIndicator components.
This ticket would be to iterate the solution to use a more concrete and explicit render cycle.

**G title:** Improve logic for displaying code status markers in document editors

**G description:** CONTEXT
WHAT
The current approach relies on a fixed wait time for the syntax highlighting library to finish applying styles before connecting the interactive overlays that display line-level error markers.
This task is to redesign the process to use a more direct and clear method for determining when the content is ready to be displayed.

verdict: 
terms: 
note: 

## 16. SONAR-22641

**O title:** [BE] Telemetry: record and send authentication method being used

**O description:** (empty)

**G title:** Record and transmit the login method being used

**G description:** (empty)

verdict: 
terms: 
note: 

## 17. SONAR-22807

**O title:** Allow customization of mapping used for Gitlab -> SQ permissions translation

**O description:** CONTEXT
With we are synchronizing permissions from GitLab. Some customers expressed their need for a more flexible mapping.
In this ticket we want to give them the possibility to customize the permission mapping.
WHAT
The following changes are needed in the product:
- A new API will be introduced to fetch / change the permission mapping
- The GitLab permission synchronization mechanism will be modified to take into account the custom GL permission mapping
- The GUI will allow users to change the GL permission mapping

**G title:** Allow customization of mapping used for source control platform to code quality tool permissions translation

**G description:** CONTEXT
We are currently syncing access rights from an external source. Some users have requested a more flexible way to map these rights.
This task aims to let them define their own mapping rules.

WHAT
The following changes are required:
- Add a new interface to retrieve or update the permission mapping
- Update the synchronization process to use the custom mapping
- Add a user interface for editing the permission mapping

verdict: 
terms: 
note: 

## 18. SONAR-22912

**O title:** [BE] Quality Profile export (back up) is not showing prioritized rule data

**O description:** With we introduced the ability to mark rules as prioritized for overall code. However, this data is not present in the profile exports (backup), and likely not supporting in profile imports (restore).

**G title:** The backup of the quality settings does not display the rules that have been given priority

**G description:** When users mark specific items as important for the entire system, this information is missing from the exported copies of their settings. It also likely fails to work correctly when restoring those settings from a backup.

verdict: 
terms: 
note: 

## 19. SONAR-22454

**O title:** Fix coverage condition typo in built-in quality gate page

**O description:** CONTEXT
When you go to the built-in quality gate, there is a typo in the coverage condition description.
WHAT
Fix the typo

**G title:** Correct a spelling error on the standard quality check screen

**G description:** CONTEXT
There is a spelling error in the text describing the coverage requirement on the default quality check screen.
WHAT
Correct the spelling mistake

verdict: 
terms: 
note: 

## 20. SONAR-23138

**O title:** Accessibility - Failed condition badge: use danger-bold text on danger-light bg

**O description:** (empty)

**G title:** Accessibility - Error status indicator: use bold red text on light red background

**G description:** (empty)

verdict: 
terms: 
note: 

## 21. SONAR-23149

**O title:** Improve Scala analysis: Fix crashes when re-using cached CPD tokens on PRs that are out of sync with their base branch

**O description:** (empty)

**G title:** Improve code analysis: Fix crashes when reusing cached token data on pull requests that are out of sync with their base branch

**G description:** (empty)

verdict: 
terms: 
note: 

## 22. SONAR-23325

**O title:** Webapi Changelog should reflect new impact severities (INFO, BLOCKER)

**O description:** Add changelog to endpoints:
api/issues/*
api/rules/*
api/projects/export_findings
api/qualityprofiles/compare
api/qualityprofiles/changelog

**G title:** The update log should show the new levels of importance

**G description:** Update the change logs for the following sections to show new severity levels like information and blocker: the issue list, the rule list, the project export findings, the quality profile comparison, and the quality profile history.

verdict: 
terms: 
note: 

## 23. SONAR-19710

**O title:** Support for Gradle 8

**O description:** CONTEXT
SonarQube can’t be build with Gradle 8 wrapper. Developers who want to build SonarQube need to use old version of Gradle.
This also blocks some dependencies update like com.github.johnrengelman.shadow which only supports Gradle 8.
WHAT
- Make SonarQube build compatible with Gradle 8.
- Update the wrapper
- Update the CI to use the wrapper
left out: using toolchain to control the jdk used.

**G title:** Support for build tool version 8

**G description:** CONTEXT
The software cannot be built using the latest version of the build automation tool. Developers who want to compile the code must use an older version of this tool.
This also prevents updating certain plugins, such as the one for creating fat jars, which only supports the new version.
WHAT
- Make the project build compatible with the new version of the build tool.
- Update the wrapper script.
- Update the continuous integration pipeline to use the wrapper.
left out: using toolchain to control the jdk used.

verdict: 
terms: 
note: 

## 24. SONAR-22887

**O title:** Improve Secret Detection analysis: remove FPs for S6338 following the Scanner for DotNet release scanning all files

**O description:** The Scanner for DotNet scans more files than before and we detected the FPs raised by S6338 on projects.assets.json files

**G title:** Improve secret detection analysis by removing false positives for rule S6338 after the .NET scanner began analyzing all files

**G description:** The new .NET scanner analyzes a larger number of files, which has led to false positives in the secret detection feature when examining asset configuration files.

verdict: 
terms: 
note: 

## 25. SONAR-23343

**O title:** Add impacts to regulatory report

**O description:** Context
See 
WHAT
Active rules on a Quality Profile are exported in the Regulatory report. We need to add the active rule impacts to the export

**G title:** Include calculations in the compliance document

**G description:** Context
See
WHAT
Currently, the active rules in a quality profile are included in the regulatory report. The requirement is to include the impact details of these active rules in the exported data.

verdict: 
terms: 
note: 

## 26. SONAR-23296

**O title:** AI CodeFix empty state illustration is stretched

**O description:** The disk around the “check mark” icon is not circular. It seems that the illustration was stretched. Could you please make sure to use the correct illustration in its default dimensions?

**G title:** The illustration for the empty state in the code correction feature is distorted

**G description:** The circle surrounding the checkmark icon is distorted. The image appears to be stretched out of proportion. Please ensure the graphic is displayed at its original size and shape.

verdict: 
terms: 
note: 

## 27. SONAR-22325

**O title:** Fix a11y issues on the Project Settings pages

**O description:** CONTEXT
This is based on issues raised by Deque during their a11y audit of SQ
WHAT
- Field error messages should be announced
- Field error messages should be correctly assiociated to the related input with an aria-describedby attribute
- “saving…” indicator should also be announced
- heading are out of orders, categories heading should be h2, settings headings should be h3, we should make sure to always have a category heading to ensure proper order.
- The analysis scope learn more link completely lack context (even for non impaired users), we have now idea about what we learn more, I thought first it was about the wildcards syntax. The link should be renamed to reflect what it does clearly. Some of the categories have a title and description, maybe this should be added for the analysis

**G title:** Fix accessibility problems on the project configuration screens

**G description:** CONTEXT
This is based on issues raised by accessibility experts during their audit of the software

WHAT
- Error messages for fields should be announced
- Error messages for fields should be correctly linked to the related input using an aria-describedby attribute
- The saving indicator should also be announced
- Headings are out of order, category headings should be h2, settings headings should be h3, we should make sure to always have a category heading to ensure proper order.
- The analysis scope learn more link completely lack context (even for non impaired users), we have now idea about what we learn more, I thought first it was about the wildcards syntax. The link should be renamed to reflect what it does clearly. Some of the categories have a title and description, maybe this should be added for the analysis

verdict: 
terms: 
note: 

## 28. SONAR-23068

**O title:** Improve IaC analysis

**O description:** Bug
SONARIAC-1574 Rule id's of cfn-lint issues should be correctly imported
False-Positive
SONARIAC-976 S6249 should not raise when the Resource field of the bucket policy is a list
SONARIAC-1083 S6380 should not raise an issue when a child resource defined outside of its parent resource makes it compliant
SONARIAC-1084 S6648 should not raise an issue for expression
SONARIAC-1120 S6595 shouldn't raise when "install" command is part of ARG
SONARIAC-1122 S6500 should not raise an issue if the option `--no-install-recommends` is present anywhere in the command
SONARIAC-1295 S6504 should raise an issue independently from the file extension
SONARIAC-1482 S6270 should not raise when conditions are set
SONARIAC-1491 S6949 should not raise for "Global" location
SONARIAC-1595 S6505 should not

**G title:** Improve infrastructure as code analysis

**G description:** Bug
The identifiers associated with linting errors must be accurately transferred during the import process.
False Positive
The rule should not trigger when the target resource is defined as a list.
False Positive
The rule should not trigger when a nested resource located outside its parent structure ensures compliance.
False Positive
The rule should not trigger for specific expressions.
False Positive
The rule should not trigger when the installation command appears within an argument.
False Positive
The rule should not trigger if the option to skip recommended packages is present anywhere in the command line.
Bug
The rule should trigger regardless of the file extension.
False Positive
The rule should not trigger when conditional logic is applied.
False Positive
The rule should not trigger for global locations.
False Positive

verdict: 
terms: 
note: 

## 29. SONAR-23064

**O title:** Allow users to enable AI Code Assurance for a project

**O description:** CONTEXT
We will enable developers who use AI-generated code in their projects to flag their projects and, that way, ensure that Sonar is helping them keep their code clean despite using AI-generated code.
WHAT
- We will modify the “Sonar Way” quality gate design to show as the AI-ready Quality Gate. (use-case 1).
- When listing projects, the user can see which project has AI code assurance enabled (use-case 2).
- (use-case 3)
- Projects can be manually flagged as using Gen-AI in the product UI
- On all projects flagged as using Gen-AI, Sonar way Quality Gate is enforced
- In the QG page, the user should not be allowed to change the QG of a Gen-AI project (use-case 4).
- In a Gen AI project, if there are issues in the overall code, the user should be informed about this fact (use-case

**G title:** Allow users to turn on automated code checking for a project

**G description:** CONTEXT
We will allow developers who use artificial intelligence generated code in their projects to mark their projects and ensure that the tool helps them keep their code clean despite using artificial intelligence generated code.

WHAT
- We will modify the standard quality gate design to show as the artificial intelligence ready Quality Gate.
- When listing projects, the user can see which project has artificial intelligence code assurance enabled.
- Projects can be manually marked as using artificial intelligence in the product interface.
- On all projects marked as using artificial intelligence, the standard Quality Gate is enforced.
- In the Quality Gate page, the user should not be allowed to change the Quality Gate of an artificial intelligence project.
- In an artificial intelligence project, if there are issues in the overall code, the user should be informed about this fact.

verdict: 
terms: 
note: 

## 30. SONAR-22516

**O title:** Support Modern Authentication for SMTP

**O description:** CONTEXT
See parent MMF
WHAT
In the new Administration → Configuration → General Settings → Email Notification screen, SQ Administrators will be able to configure SMTP settings with a basic auth (username & password) or a modern auth (i.e. OAuth).

**G title:** Enable modern login methods for email sending

**G description:** Context
Refer to the main task.

What
On the new administration configuration general settings email notification page, system administrators can set up mail server details using either standard username and password login or modern identity verification methods.

verdict: 
terms: 
note: 
