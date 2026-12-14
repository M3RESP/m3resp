import styles from './AppBar.module.css';
import { SessionMenu } from './SessionMenu';
import { Tabs } from './Tabs';
import { ThemeButton } from './ThemeButton';

export function AppBar() {
  return (
    <header className={styles.appBar}>
      <div className={styles.left}>
        <div className={styles.brand}>
          <SessionMenu />
          <span className={styles.brandName}>
            <span className={styles.brandMark} role="img" aria-label="M3RESP">
              M<span className={styles.brandThree}>3</span>RESP
            </span>
            <span className={styles.brandTag}>workspace</span>
          </span>
        </div>
        <Tabs />
      </div>
      <div className={styles.right}>
        <ThemeButton />
      </div>
    </header>
  );
}
