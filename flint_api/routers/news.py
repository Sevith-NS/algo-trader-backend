"""Global news feed with sentiment."""
from fastapi import APIRouter, Depends, Response

import news_engine

from ..ratelimit import limit
from ._common import cache, unwrap

router = APIRouter(tags=["news"])


@router.get("/news", dependencies=[Depends(limit("standard"))])
def global_news(response: Response):
    result = unwrap(news_engine.get_global_news())
    cache(response, 300)
    return result
