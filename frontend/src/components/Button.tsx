import type { ButtonHTMLAttributes } from 'react';

import styles from './Button.module.css';
import { classNames } from './classNames';

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  kind?: 'normal' | 'quiet' | 'primary';
  iconOnly?: boolean;
}

export function Button({
  kind = 'normal',
  iconOnly = false,
  className,
  type = 'button',
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={classNames(
        styles.button,
        kind !== 'normal' && styles[kind],
        iconOnly && styles.icon,
        className,
      )}
      {...props}
    />
  );
}
