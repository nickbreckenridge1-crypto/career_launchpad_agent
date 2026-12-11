import os
import requests
import pandas as pd
from dotenv import load_dotenv
from langchain.tools import tool

# read the API keys (Adzuna, O*NET) from the .env file
load_dotenv()


@tool
def skill_gap(resume_skills: str, job_skills: str):
    """
    Use this tool when the student wants to compare their skills with a job.
    Pass two comma separated lists. Returns matched and missing skills.
    resume_skills: skills ONLY from the student's resume or chat, ex. "Excel, SQL"
    job_skills: skills from the job description, ex. "SQL, Tableau"
    Do NOT use this tool if you don't know the student's skills yet (ask first),
    or for general questions like "what does a data analyst do?".
    """
    print("\n>>> TOOL CALLED: skill_gap")
    print(f"    resume_skills = {resume_skills}")
    print(f"    job_skills = {job_skills}")

    # split the text into lists, remove extra spaces, and make everything lowercase
    # so "SQL" and " sql" count as the same skill
    have = [s.strip().lower() for s in resume_skills.split(",") if s.strip()]
    need = [s.strip().lower() for s in job_skills.split(",") if s.strip()]

    # bad input: tell the LLM what is wrong instead of crashing
    if len(have) == 0 or len(need) == 0:
        result = "Error: both resume_skills and job_skills need at least one skill."
        print(f"<<< skill_gap returned:\n{result}")
        return result

    matched = []
    missing = []
    for skill in need:
        # count it as a match if either skill contains the other,
        # ex. "communication" matches "stakeholder communication"
        found = False
        for h in have:
            if skill in h or h in skill:
                found = True
        if found:
            matched.append(skill)
        else:
            missing.append(skill)

    match_rate = round(100 * len(matched) / len(need))
    result = f"Matched: {', '.join(matched)}\nMissing: {', '.join(missing)}\nMatch rate: {match_rate}%"
    print(f"<<< skill_gap returned:\n{result}")
    return result


@tool
def build_semester_plan(missing_skills: str, semesters_left: int = 4):
    """
    Use this tool to build a semester by semester plan after you know the student's
    missing skills (usually from skill_gap). It matches each missing skill to courses,
    clubs, and certifications and spreads them across the semesters left.
    missing_skills: comma separated list, ex. "tableau, sql, project management"
    semesters_left: how many semesters until graduation (1 to 8)
    Do NOT use this tool before you know which skills are missing, or to answer
    questions about what a single course covers (use the course documents for that).
    """
    print("\n>>> TOOL CALLED: build_semester_plan")
    print(f"    missing_skills = {missing_skills}")
    print(f"    semesters_left = {semesters_left}")

    # bad input: semesters_left must be between 1 and 8 (also avoids dividing by 0 below)
    if semesters_left < 1 or semesters_left > 8:
        result = "Error: semesters_left must be between 1 and 8. Ask the student how many semesters they have left."
        print(f"<<< build_semester_plan returned:\n{result}")
        return result

    try:
        catalog = pd.read_csv("tool_files/courses_clubs_certs.csv")
    except Exception as e:
        result = f"Error: could not read the course catalog: {str(e)}"
        print(f"<<< build_semester_plan returned:\n{result}")
        return result

    skills = [s.strip().lower() for s in missing_skills.split(",") if s.strip()]

    # find every catalog row that teaches one of the missing skills
    rows = []
    for skill in skills:
        hits = catalog[catalog["skills"].str.contains(skill, regex=False)]
        for _, item in hits.iterrows():
            rows.append({"item": item["name"], "type": item["type"],
                         "skill": skill, "level": item["level"]})

    if not rows:
        result = "No catalog items found for those skills"
        print(f"<<< build_semester_plan returned:\n{result}")
        return result

    # remove repeats and put beginner items first so the plan builds up in difficulty
    plan = pd.DataFrame(rows).drop_duplicates(subset="item").sort_values("level")
    # spread the items across the semesters: 1, 2, 3, 1, 2, 3...
    plan["semester"] = [f"Semester {i % semesters_left + 1}" for i in range(len(plan))]
    plan = plan.sort_values("semester")
    result = plan[["semester", "type", "item", "skill"]].to_string(index=False)
    print(f"<<< build_semester_plan returned:\n{result}")
    return result


@tool
def search_jobs(job_title: str, city: str = ""):
    """
    Use this tool when the student wants to see current job or internship postings,
    ex. "find business analyst internships in Chicago". Returns title, company,
    location, salary range, and a link for each posting.
    job_title: the role to search for, ex. "data analyst intern"
    city: a US city, ex. "Kansas City". Leave empty to search the whole US.
    Do NOT use this tool for general questions about what a job involves or which
    skills it needs, only when the student wants actual postings.
    """
    print("\n>>> TOOL CALLED: search_jobs")
    print(f"    job_title = {job_title}")
    print(f"    city = {city}")

    url = "https://api.adzuna.com/v1/api/jobs/us/search/1"
    params = {
        "app_id": os.getenv("ADZUNA_APP_ID"),
        "app_key": os.getenv("ADZUNA_APP_KEY"),
        "what": job_title,
        "where": city,
        # 5 postings is enough for the student and keeps the text the LLM reads short
        "results_per_page": 5,
    }

    try:
        # call the Adzuna API
        response = requests.get(url, params=params, timeout=15)

        # if Adzuna answers with an error (ex. 429 = too many requests), only report the
        # status code. The full error text includes the URL, which contains our API key.
        if response.status_code != 200:
            result = f"Job search error: Adzuna returned status {response.status_code}. Try again in a minute."
            print(f"<<< search_jobs returned:\n{result}")
            return result

        # turn the answer into a Python dictionary
        results = response.json()["results"]

        if not results:
            result = f"No postings found for {job_title} in {city}."
            print(f"<<< search_jobs returned:\n{result}")
            return result

        # keep only the fields the student needs
        rows = []
        for job in results:
            rows.append({
                "title": job["title"],
                "company": job["company"]["display_name"],
                "location": job["location"]["display_name"],
                "salary_min": job["salary_min"],
                "salary_max": job["salary_max"],
                "salary_estimated": job["salary_is_predicted"] == "1",
                "link": job["redirect_url"],
            })
        result = pd.DataFrame(rows).to_string(index=False)
    # if the API call fails this will tell the LLM but the Agent will not break.
    # We don't include the error text here because it can contain the URL with our API key.
    except Exception:
        result = "Job search error: could not reach the job search API."

    print(f"<<< search_jobs returned:\n{result}")
    return result


@tool
def get_occupation_skills(occupation: str):
    """
    Use this tool when the student asks what skills or knowledge a career requires,
    ex. "what skills does a financial analyst need?". It looks the occupation up in
    the U.S. Department of Labor's O*NET database and returns its top skills and
    knowledge areas. Use the result as the job_skills for skill_gap.
    occupation: an occupation name, ex. "management analyst" or "data scientist"
    Do NOT use this tool if the student already gave you a job description with the
    skills listed; use those skills instead.
    """
    print("\n>>> TOOL CALLED: get_occupation_skills")
    print(f"    occupation = {occupation}")

    base_url = "https://api-v2.onetcenter.org"
    headers = {"X-API-Key": os.getenv("ONET_API_KEY")}

    try:
        # Step 1: search for the occupation to get its O*NET code, ex. 15-2051.00
        search = requests.get(f"{base_url}/online/search", params={"keyword": occupation},
                              headers=headers, timeout=15)
        search.raise_for_status()
        first_match = search.json()["occupation"][0]
        code = first_match["code"]
        title = first_match["title"]

        # Step 2: use the code to get the occupation's skills and knowledge
        skills = requests.get(f"{base_url}/online/occupations/{code}/summary/skills",
                              headers=headers, timeout=15).json()
        knowledge = requests.get(f"{base_url}/online/occupations/{code}/summary/knowledge",
                                 headers=headers, timeout=15).json()

        skill_names = [s["name"] for s in skills["element"]]
        knowledge_names = [k["name"] for k in knowledge["element"]]
        result = (f"Occupation: {title} ({code})\n"
                  f"Skills: {', '.join(skill_names)}\n"
                  f"Knowledge: {', '.join(knowledge_names)}")
    except Exception as e:
        result = f"O*NET error: {str(e)}"

    print(f"<<< get_occupation_skills returned:\n{result}")
    return result
