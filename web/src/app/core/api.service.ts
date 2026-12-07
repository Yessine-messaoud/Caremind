import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, throwError } from 'rxjs';

import { AskRequest, AskResult, Meta } from './api.models';

/** Error kinds the UI explains to the user (never a raw stack trace). */
export type ApiErrorKind = 'offline' | 'photo_unavailable' | 'bad_photo' | 'server';

export class ApiError extends Error {
  constructor(
    readonly kind: ApiErrorKind,
    readonly detail: string,
  ) {
    super(detail);
  }
}

export function toApiError(error: HttpErrorResponse): ApiError {
  const detail = typeof error.error?.detail === 'string' ? error.error.detail : error.message;
  if (error.status === 0 || error.status === 502 || error.status === 504) {
    return new ApiError('offline', detail);
  }
  if (error.status === 503) return new ApiError('photo_unavailable', detail);
  if (error.status === 422) return new ApiError('bad_photo', detail);
  return new ApiError('server', detail);
}

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api';

  meta(): Observable<Meta> {
    return this.http
      .get<Meta>(`${this.base}/meta`)
      .pipe(catchError((e: HttpErrorResponse) => throwError(() => toApiError(e))));
  }

  ask(request: AskRequest): Observable<AskResult> {
    return this.http
      .post<AskResult>(`${this.base}/ask`, request)
      .pipe(catchError((e: HttpErrorResponse) => throwError(() => toApiError(e))));
  }
}
