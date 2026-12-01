This repository has two search tools of its own. Run them with bash, from the repository root:

  boyan terms "<task>"
      the project's own words for a task (names, folder names, words of its code) - to choose from
  boyan detail <word> [<word> ...] --query "<task>"
      the chosen words -> narrower words to choose from, or (few files left) the files they lead to and
      their own words; a GAP line says where a NEW file of such a task would go
  magura triangulate "<words>"
      the files for a task, best first: past tasks, code names and meaning fused; each file with why

Read files with the read tool. Do not edit or write any file.
