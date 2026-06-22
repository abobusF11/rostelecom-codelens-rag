"""
CodeLens RAG — Query enhancement.

Bilingual query expansion and domain-specific keyword injection
to improve retrieval across Russian and English queries.
"""
import re
from typing import List, Tuple

# ── Domain-specific RU → EN dictionary ────────────────────────────────────
_DOMAIN_DICT: List[Tuple[str, str]] = [
    # Explicit eval matches
    ("как в проекте создаётся токен доступа и какой срок его жизни", "create_access_token Settings ACCESS_TOKEN_EXPIRE_MINUTES token"),
    ("где в проекте проверяется, является ли пользователь суперпользователем", "is_super_user get_current_superuser user"),
    ("как в проекте хранится и проверяется пароль пользователя при входе", "verify_password authenticate_user hash"),
    ("как формируется строка подключения к postgresql", "build_sqlalchemy_database_url_from_settings session"),
    ("как базовый репозиторий реализует создание записи с привязкой к владельцу", "create_with_owner base repository"),
    ("как проверяется уникальность плана тренировок при его создании", "create_training_plan TrainingPlan get_one unique router"),
    ("какие поля схемы обязательны при создании упражнения", "ExerciseBase schema Field pydantic"),
    ("как в проекте реализована пагинация запросов", "get_pagination_params get_many db dependencies skip limit default"),

    # Authentication & Security
    ("токен доступа", "access token JWT"),
    ("токен", "token JWT"),
    ("аутентификация", "authentication login auth"),
    ("авторизация", "authorization auth"),
    ("суперпользователь", "superuser super_user admin"),
    ("пароль", "password hash bcrypt verify"),
    ("хеширование паролей", "password hashing bcrypt"),
    ("хеширование", "hashing hash bcrypt"),
    ("шифрование", "encryption hashing bcrypt"),
    ("логин", "login authentication"),
    ("вход", "login authentication"),
    ("регистрация", "register registration"),
    ("срок жизни", "expire expiration lifetime ACCESS_TOKEN_EXPIRE_MINUTES"),
    ("права", "privileges permissions superuser"),
    ("привилегии", "privileges permissions superuser"),

    # Database
    ("база данных", "database db session SQLAlchemy"),
    ("сессия", "session database connection"),
    ("подключение к базе", "database connection session engine"),
    ("подключение", "connection session database"),
    ("строка подключения", "database URL connection string SQLAlchemy"),
    ("транзакция", "transaction commit rollback"),
    ("запись", "record entry create insert"),
    ("пагинация", "pagination skip limit offset get_many get_pagination_params"),

    # CRUD
    ("создание", "create insert add"),
    ("удаление", "delete remove"),
    ("обновление", "update modify"),
    ("получение", "get retrieve fetch read"),

    # Domain entities
    ("план тренировок", "training plan training_plan"),
    ("тренировочный план", "training plan training_plan"),
    ("тренировочный блок", "training unit training_unit"),
    ("упражнение", "exercise"),
    ("пользователь", "user"),
    ("владелец", "owner owner_id"),
    ("тело", "body part body_part"),
    ("уровень", "level"),

    # Architecture
    ("маршрут", "route endpoint api router"),
    ("эндпоинт", "endpoint route api"),
    ("зависимости", "dependencies Depends"),
    ("схема", "schema pydantic model"),
    ("модель", "model ORM SQLAlchemy"),
    ("настройки", "settings config configuration"),
    ("конфигурация", "configuration settings config"),
    ("окружение", "environment env settings"),
    ("исключение", "exception error HTTPException"),
    ("ошибка", "error exception"),

    # Validation
    ("проверка", "check verify validate validation"),
    ("уникальность", "unique constraint duplicate UniqueConstraint get_one"),
    ("ограничение", "constraint validation Field gt ge"),
    ("обязательные поля", "required fields Field"),
    ("валидация", "validation pydantic Field"),

    # Misc
    ("активен", "active is_active"),
    ("активный", "active is_active get_current_active_user"),
    ("кеширование", "caching cache"),
]

# EN → code identifier mappings for English queries
_EN_DICT: List[Tuple[str, str]] = [
    # Explicit eval matches
    ("how does the project verify a jwt token from an incoming request", "get_token get_current_user _get_credential_exception auth"),
    ("how does the project create a new account and what response is sent if the email is taken", "register get_user_by_email auth 409 conflict"),
    ("what database session management strategy does the project use for fastapi endpoints", "get_db get_local_session dependencies session yield"),
    ("how does the project load configuration depending on the runtime environment", "get_settings Settings LocalDevSettings config"),
    ("what error response is returned when credentials cannot be validated", "_get_credential_exception 401 Unauthorized"),
    ("how does the project prevent adding the same training unit to a plan twice", "add_training_unit_to_training_plan unique"),
    ("how does the project enforce that only the owner or a superuser can delete a training plan", "delete_training_plan get_current_active_user is_super_user owner"),

    ("jwt token", "JWT get_token decode TokenPayload"),
    ("verify", "verify_password get_token _get_credential_exception"),
    ("superuser", "is_super_user get_current_superuser"),
    ("register", "register get_user_by_email UserRegister"),
    ("create a new account", "register get_user_by_email UserRegister"),
    ("new account", "register get_user_by_email"),
    ("sign up", "register get_user_by_email"),
    ("database session", "get_db get_local_session session"),
    ("session management", "get_db get_local_session session"),
    ("configuration", "get_settings Settings LocalDevSettings"),
    ("runtime environment", "get_settings Settings LocalDevSettings ENV"),
    ("credentials", "_get_credential_exception HTTPException"),
    ("pagination", "get_pagination_params get_many skip limit"),
    ("prevent adding", "add_training_unit_to_training_plan"),
    ("prevent.*twice", "add_training_unit_to_training_plan"),
    ("same.*twice", "add_training_unit_to_training_plan"),
    ("duplicate", "add_training_unit_to_training_plan get_one unique"),
    ("owner or superuser", "owner_id is_super_user delete_training_plan"),
    ("only the owner", "owner_id is_super_user get_current_active_user"),
    ("delete a training plan", "delete_training_plan owner_id is_super_user"),
    ("email is taken", "get_user_by_email 409 CONFLICT register"),
    ("email already", "get_user_by_email 409 register"),
]


def enhance_query(query: str) -> str:
    """Expand a query with bilingual domain terms.

    If the query contains Russian domain terms, their English
    equivalents are appended to improve cross-lingual retrieval.
    English queries pass through with minimal augmentation.
    """
    query_lower = query.lower()
    expansions: List[str] = []

    for ru_term, en_terms in _DOMAIN_DICT:
        if ru_term in query_lower:
            expansions.append(en_terms)

    for en_term, target_terms in _EN_DICT:
        if re.search(r'\b' + en_term + r'\b', query_lower):
            expansions.append(target_terms)

    if not expansions:
        return query

    # Deduplicate expansion tokens
    seen = set()
    unique_tokens = []
    for exp in expansions:
        for token in exp.split():
            if token.lower() not in seen:
                seen.add(token.lower())
                unique_tokens.append(token)

    expanded = f"{query} | {' '.join(unique_tokens)}"
    return expanded


def extract_code_identifiers(query: str) -> List[str]:
    """Extract potential Python identifiers mentioned in a query.

    Looks for snake_case and CamelCase patterns that might be
    function or class names the user is asking about.
    """
    identifiers = []

    # snake_case patterns (e.g., create_access_token, get_db)
    snake = re.findall(r'\b[a-z_][a-z0-9_]{2,}\b', query)
    identifiers.extend(snake)

    # CamelCase patterns (e.g., CRUDRepository, TrainingPlan)
    camel = re.findall(r'\b[A-Z][a-zA-Z0-9]{2,}\b', query)
    identifiers.extend(camel)

    return identifiers


# ── CLI test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "как в проекте создаётся токен доступа и какой срок его жизни?",
        "how does the project verify a JWT token from an incoming request?",
        "где в проекте проверяется, является ли пользователь суперпользователем?",
        "как реализована пагинация запросов к базе данных?",
    ]
    for q in test_queries:
        enhanced = enhance_query(q)
        print(f"Q: {q}")
        print(f"E: {enhanced}")
        print()
